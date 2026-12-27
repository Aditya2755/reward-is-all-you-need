"""Score the trained agent against random moves:  python -m snake.agents.dqn.evaluate"""
import argparse
from pathlib import Path

import numpy as np
import torch

from snake.agents.dqn.q_network import QNetwork
from snake.envs.snake_env import SnakeEnv

DEFAULT = Path(__file__).resolve().parents[2] / "weights" / "snake_dqn.pth"


def load_policy(path=DEFAULT):
    """Load saved weights and return a function: state -> best action."""
    net = QNetwork()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()

    def policy(state):
        with torch.no_grad():
            return net(torch.from_numpy(state)).argmax().item()

    return policy


def random_policy(_state):
    return np.random.randint(3)


def play_game(policy, max_steps=5000):
    env = SnakeEnv()
    state, score = env.reset(), 0
    for _ in range(max_steps):
        state, reward, done = env.step(policy(state))
        if done:
            break
        score += reward
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=DEFAULT)
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    for name, policy in (("trained", load_policy(args.weights)), ("random", random_policy)):
        s = [play_game(policy) for _ in range(args.games)]
        print(f"{name:8s} average {np.mean(s):5.2f} | median {np.median(s):4.1f} | "
              f"best {max(s)} | worst {min(s)} | {args.games} games")


if __name__ == "__main__":
    main()
