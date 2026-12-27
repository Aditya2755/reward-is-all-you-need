"""Train the Snake agent:  python -m snake.agents.dqn.train"""
import argparse
import csv
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch

from snake.agents.dqn.agent import DQNAgent
from snake.envs.snake_env import SnakeEnv

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
MAX_STEPS_WITHOUT_FOOD = 2000  # stop a game if the snake only goes in circles


def play_and_learn(env, agent):
    """Play one game, learning after every move. Returns the food eaten."""
    state, score, hungry = env.reset(), 0, 0
    while hungry < MAX_STEPS_WITHOUT_FOOD:
        action = agent.act(state)
        next_state, reward, done = env.step(action)
        agent.remember(state, action, reward, next_state, done)
        agent.train_step()
        state = next_state
        if done:
            break
        score += reward
        hungry = 0 if reward else hungry + 1
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=WEIGHTS / "my_snake.pth")
    p.add_argument("--log", type=Path, help="save every score to this CSV file")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env, agent = SnakeEnv(), DQNAgent()
    recent, scores = deque(maxlen=50), []
    for ep in range(1, args.episodes + 1):
        score = play_and_learn(env, agent)
        recent.append(score)
        scores.append(score)
        if ep % 50 == 0:
            print(f"game {ep:4d} | average of last 50: {np.mean(recent):5.1f} | "
                  f"epsilon {agent.epsilon:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.online_net.state_dict(), args.out)
    print(f"saved {args.out}")
    if args.log:
        with open(args.log, "w", newline="") as f:
            csv.writer(f).writerows([("game", "score"), *enumerate(scores, 1)])


if __name__ == "__main__":
    main()
