"""Train a DQN agent on 2048 and compare it with the random baseline.

Usage (from the project root):
    python train_dqn.py --episodes 2000
    python train_dqn.py --episodes 50 --eval-episodes 10   # quick smoke run
"""

import argparse
import os

import numpy as np

from agents.dqn_agent import DQNAgent
from agents.random_agent import RandomAgent
from engine.game import Game
from engine.rewards import RewardCalculator


def play_episode(env, agent, learn=False, greedy=False):
    state, done = env.reset(), False
    losses = []
    while not done:
        valid = env.valid_actions()
        if isinstance(agent, DQNAgent):
            action = agent.choose_action(state, valid, greedy=greedy)
        else:
            action = agent.choose_action(state, valid)
        next_state, reward, done, info = env.step(action)

        if learn:
            agent.remember(state, action, reward, next_state, done, info["valid_actions"])
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
        state = next_state

    return env.score, env.max_tile, (np.mean(losses) if losses else None)


def evaluate(agent, episodes, seed):
    """Greedy play on a fixed set of seeds, so every agent sees the same games."""
    env = Game(seed)
    scores, tiles = [], []
    for _ in range(episodes):
        score, tile, _ = play_episode(env, agent, greedy=True)
        scores.append(score)
        tiles.append(tile)
    return np.array(scores), np.array(tiles)


def summarize(name, scores, tiles):
    best, counts = np.unique(tiles, return_counts=True)
    dist = ", ".join(f"{t}:{c}" for t, c in zip(best, counts))
    print(f"{name:>6}  mean {scores.mean():8.1f}  median {np.median(scores):7.0f}  "
          f"max {scores.max():6d}  | max tile dist {dist}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--checkpoint", default="checkpoints/dqn.pt")
    args = p.parse_args()

    # Raw merge rewards go from 4 to several thousand over a game; log scaling
    # keeps TD targets in a stable range. Game.score stays the raw score.
    env = Game(args.seed, RewardCalculator(log_merge=True))
    agent = DQNAgent(seed=args.seed)

    window_scores, window_tiles, window_losses = [], [], []
    for ep in range(1, args.episodes + 1):
        score, tile, loss = play_episode(env, agent, learn=True)
        window_scores.append(score)
        window_tiles.append(tile)
        if loss is not None:
            window_losses.append(loss)

        if ep % args.log_every == 0:
            loss_str = f"{np.mean(window_losses):.4f}" if window_losses else "warmup"
            print(f"ep {ep:5d}  steps {agent.steps:7d}  eps {agent.epsilon:.3f}  "
                  f"score {np.mean(window_scores):7.1f}  max tile {max(window_tiles):5d}  "
                  f"loss {loss_str}")
            window_scores, window_tiles, window_losses = [], [], []

    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    agent.save(args.checkpoint)
    print(f"saved {args.checkpoint}")

    eval_seed = 10_000 + args.seed  # held-out games, different from training
    print(f"\neval over {args.eval_episodes} games (seed {eval_seed}):")
    summarize("dqn", *evaluate(agent, args.eval_episodes, eval_seed))
    summarize("random", *evaluate(RandomAgent(seed=args.seed), args.eval_episodes, eval_seed))


if __name__ == "__main__":
    main()
