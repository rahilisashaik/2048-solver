from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class Transition:
    """One step of experience: (s, a, r, s', done)."""

    state: NDArray
    action: int
    reward: float
    next_state: NDArray
    done: bool
    next_valid: NDArray | None = None


@dataclass
class Batch:
    """A sampled minibatch, one array per field, first dimension = batch size."""

    states: NDArray       # (B, 4, 4) int32
    actions: NDArray      # (B,)      int64
    rewards: NDArray      # (B,)      float32
    next_states: NDArray  # (B, 4, 4) int32
    dones: NDArray        # (B,)      bool
    next_valid: NDArray   # (B, 4)    bool, legal actions in next_state


class ReplayBuffer:
    """Fixed-capacity circular experience buffer backed by numpy arrays.

    When full, the oldest transitions are overwritten. Sampling is uniform
    and uses a seeded numpy RNG, so batches are reproducible.
    """

    def __init__(self, capacity=1_000_000, board_shape=(4, 4), n_actions=4, seed=None):
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)

        self.states = np.zeros((self.capacity, *board_shape), dtype=np.int32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, *board_shape), dtype=np.int32)
        self.dones = np.zeros(self.capacity, dtype=bool)
        self.next_valid = np.ones((self.capacity, n_actions), dtype=bool)

        self._next = 0   # index the next transition is written to
        self._size = 0

    def add(self, state, action, reward, next_state, done, next_valid=None):
        """next_valid: boolean mask of legal actions in next_state. If omitted,
        all actions are treated as legal."""
        i = self._next
        self.states[i] = state          # copies into the buffer
        self.actions[i] = int(action)   # accepts Action enum or int
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = done
        self.next_valid[i] = True if next_valid is None else next_valid

        self._next = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def add_transition(self, t: Transition):
        self.add(t.state, t.action, t.reward, t.next_state, t.done, t.next_valid)

    def sample(self, batch_size) -> Batch:
        if batch_size > self._size:
            raise ValueError(
                f"Cannot sample {batch_size} transitions; buffer holds {self._size}."
            )
        idx = self.rng.choice(self._size, size=batch_size, replace=False)
        return Batch(
            states=self.states[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            next_states=self.next_states[idx],
            dones=self.dones[idx],
            next_valid=self.next_valid[idx],
        )

    def __len__(self):
        return self._size
