"""Solver simulation: one game played step by step by an agent.

SolverSession holds the game and agent; each step() returns the decision
(per-action Q values for the DQN) and the resulting board so the page can
show what the agent chose before showing what happened.
"""

import glob
import os
import threading

import numpy as np

from agents.random_agent import RandomAgent
from engine.actions import Action
from engine.board_ops import apply_move
from engine.game import Game

CHECKPOINT_DIR = "checkpoints"
AGENTS = ("dqn", "random")


def list_checkpoints():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(CHECKPOINT_DIR, "*.pt")))


class SolverSession:
    def __init__(self, agent, seed, checkpoint=None):
        if agent not in AGENTS:
            raise ValueError(f"Unknown agent {agent!r}")
        self.agent_name = agent
        self.seed = seed
        self.env = Game(seed)

        if agent == "dqn":
            if checkpoint not in list_checkpoints():  # also blocks path traversal
                raise ValueError(f"Unknown checkpoint {checkpoint!r}")
            from agents.dqn_agent import DQNAgent  # imports torch; only when needed
            self.agent = DQNAgent(seed=seed, buffer_capacity=1)
            self.agent.load(os.path.join(CHECKPOINT_DIR, checkpoint))
        else:
            self.agent = RandomAgent(seed=seed, buffer_capacity=1)

    def state(self):
        return {
            "board": self.env.board.tolist(),
            "score": self.env.score,
            "moves": self.env.moves,
            "max_tile": self.env.max_tile,
            "done": self.env.done,
            "seed": self.seed,
        }

    def step(self):
        if self.env.done:
            raise ValueError("Game is over")

        before = self.env.board
        valid = self.env.valid_actions()

        q_values = None
        if self.agent_name == "dqn":
            q_values = [float(q) for q in self.agent.q_values(before)]
            action = self.agent.choose_action(before, valid, greedy=True)
        else:
            action = self.agent.choose_action(before, valid)

        after, reward, done, info = self.env.step(action)

        # Where the random tile landed: the board after sliding, diffed against the result.
        slid, _, _, _ = apply_move(before, Action(action).name)
        spawned = np.argwhere(slid != after)
        spawn = spawned[0].tolist() if len(spawned) == 1 else None

        return {
            "before": before.tolist(),
            "action": Action(action).name,
            "valid_actions": valid,
            "q_values": q_values,           # order: UP, DOWN, LEFT, RIGHT
            "reward": reward,
            "after": after.tolist(),
            "spawn": spawn,
            **self.state(),
        }


class SessionHolder:
    """One session at a time (single local user); a lock keeps requests from interleaving."""

    def __init__(self):
        self.lock = threading.Lock()
        self.session = None

    def new(self, agent, seed, checkpoint):
        with self.lock:
            self.session = SolverSession(agent, seed, checkpoint)
            return {**self.session.state(), "agent": agent}

    def step(self):
        with self.lock:
            if self.session is None:
                raise ValueError("No game started")
            return self.session.step()
