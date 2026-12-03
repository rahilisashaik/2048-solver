import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.replay_buffer import ReplayBuffer
from engine.actions import Action

N_ACTIONS = len(Action)
N_EXPONENTS = 16  # tiles up to 2^15 = 32768; exponent 0 means empty


def encode_boards(boards):
    """(B, 4, 4) tile values -> (B, 16 * 16) one-hot of log2 exponents.

    Raw tile values span 2..32768, which is a terrible scale for a network,
    and tiles are categorical anyway (a 4 is not "twice" a 2 in any useful
    sense for move choice). Each cell becomes a 16-way one-hot.
    """
    boards = np.asarray(boards)
    exps = np.zeros(boards.shape, dtype=np.int64)
    nz = boards > 0
    exps[nz] = np.log2(boards[nz]).astype(np.int64)
    exps = np.minimum(exps, N_EXPONENTS - 1)
    onehot = np.eye(N_EXPONENTS, dtype=np.float32)[exps]  # (B, 4, 4, 16)
    return torch.from_numpy(onehot.reshape(len(boards), -1))


class QNetwork(nn.Module):
    """MLP mapping an encoded board to one Q value per action."""

    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16 * N_EXPONENTS, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    """Double DQN with a target network, epsilon-greedy exploration, and
    action masking.

    - online (main) network: picks actions and is trained by backprop.
    - target network: a lagged copy used to compute TD targets, synced every
      target_sync learn steps. Keeps the regression target from moving with
      every gradient step.
    - Double DQN target: the online net picks the best next action, the target
      net scores it. Reduces the overestimation bias of plain max-Q targets.
    - Masking: invalid moves are never chosen, and the max over next actions
      only considers moves that are legal in the next state.
    """

    def __init__(
        self,
        seed=None,
        gamma=0.99,
        lr=1e-4,
        batch_size=64,
        buffer_capacity=100_000,
        warmup=1_000,
        target_sync=1_000,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=50_000,
        hidden=256,
        grad_clip=10.0,
        device="cpu",
    ):
        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)

        self.online = QNetwork(hidden).to(self.device)
        self.target = copy.deepcopy(self.online)
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.memory = ReplayBuffer(capacity=buffer_capacity, seed=seed)

        self.gamma = gamma
        self.batch_size = batch_size
        self.warmup = warmup
        self.target_sync = target_sync
        self.eps_start, self.eps_end, self.eps_decay_steps = eps_start, eps_end, eps_decay_steps
        self.grad_clip = grad_clip

        self.steps = 0        # environment steps seen (drives epsilon)
        self.learn_steps = 0  # gradient updates done (drives target sync)

    # ---- acting ---------------------------------------------------------

    @property
    def epsilon(self):
        frac = min(1.0, self.steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def q_values(self, state):
        """Q value per action for a single board, as a numpy array of 4."""
        with torch.no_grad():
            x = encode_boards(state[None]).to(self.device)
            return self.online(x)[0].cpu().numpy()

    def choose_action(self, state, valid_actions=None, greedy=False):
        valid = _to_mask(valid_actions)
        legal = np.flatnonzero(valid)
        if len(legal) == 0:
            legal = np.arange(N_ACTIONS)

        if not greedy and self.rng.random() < self.epsilon:
            return Action(int(legal[self.rng.integers(len(legal))]))

        q = self.q_values(state)
        q[~valid] = -np.inf
        return Action(int(np.argmax(q)))

    # ---- learning -------------------------------------------------------

    def remember(self, state, action, reward, next_state, done, next_valid_actions=None):
        self.steps += 1
        self.memory.add(state, action, reward, next_state, done, _to_mask(next_valid_actions))

    def learn(self):
        """One gradient step on a sampled minibatch. Returns the loss, or None
        while the buffer is still warming up."""
        if len(self.memory) < max(self.warmup, self.batch_size):
            return None

        b = self.memory.sample(self.batch_size)
        states = encode_boards(b.states).to(self.device)
        next_states = encode_boards(b.next_states).to(self.device)
        actions = torch.from_numpy(b.actions).to(self.device)
        rewards = torch.from_numpy(b.rewards).to(self.device)
        dones = torch.from_numpy(b.dones).to(self.device)
        next_valid = torch.from_numpy(b.next_valid).to(self.device)

        # Q(s, a) for the actions actually taken.
        q_sa = self.online(states).gather(1, actions[:, None]).squeeze(1)

        # TD target: r + gamma * Q_target(s', argmax_a' Q_online(s', a')),
        # with a' restricted to legal moves and no bootstrap on terminal s'.
        with torch.no_grad():
            next_q_online = self.online(next_states).masked_fill(~next_valid, -torch.inf)
            next_a = next_q_online.argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_a).squeeze(1)
            bootstrap = (~dones) & next_valid.any(dim=1)
            next_q = torch.where(bootstrap, next_q, torch.zeros_like(next_q))
            target = rewards + self.gamma * next_q

        loss = F.smooth_l1_loss(q_sa, target)

        # Backprop: gradients of the Huber TD loss w.r.t. online weights only.
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_sync == 0:
            self.sync_target()

        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    # ---- persistence ----------------------------------------------------

    def save(self, path):
        torch.save(
            {
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "steps": self.steps,
                "learn_steps": self.learn_steps,
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ckpt["online"])
        self.target.load_state_dict(ckpt["target"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.steps = ckpt["steps"]
        self.learn_steps = ckpt["learn_steps"]


def _to_mask(valid_actions):
    """List of action names / ints / Action -> bool mask of length 4.
    None means all actions are allowed."""
    if valid_actions is None:
        return np.ones(N_ACTIONS, dtype=bool)
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for a in valid_actions:
        mask[Action[a] if isinstance(a, str) else int(a)] = True
    return mask
