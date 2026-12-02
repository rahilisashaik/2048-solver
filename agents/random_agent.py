import numpy as np

from agents.replay_buffer import ReplayBuffer
from engine.actions import Action


class RandomAgent:
    """Uniform random baseline.

    If valid_actions is passed to choose_action, it only picks among moves
    that change the board; otherwise it picks from all four, so invalid
    moves are possible (useful for measuring how often that happens).
    """

    def __init__(self, seed=None, buffer_capacity=1_000_000):
        self.rng = np.random.default_rng(seed)
        self.memory = ReplayBuffer(capacity=buffer_capacity, seed=seed)

    def choose_action(self, state=None, valid_actions=None):
        if valid_actions:
            choices = [Action[a] if isinstance(a, str) else Action(a) for a in valid_actions]
        else:
            choices = list(Action)
        return choices[self.rng.integers(len(choices))]

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
