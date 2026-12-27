"""Watch the trained agent play live:  python -m snake.agents.dqn.play"""
import argparse
from pathlib import Path

import pygame

from snake.agents.dqn.evaluate import DEFAULT, load_policy
from snake.envs.snake_env import GRID, SnakeEnv

CELL = 24
BACK, HEAD, BODY, FOOD, TEXT = (13, 17, 23), (240, 246, 252), (46, 160, 67), (248, 81, 73), (139, 148, 158)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=DEFAULT)
    p.add_argument("--fps", type=int, default=15)
    args = p.parse_args()

    policy, env = load_policy(args.weights), SnakeEnv()
    state, score, best = env.reset(), 0, 0

    pygame.init()
    screen = pygame.display.set_mode((GRID * CELL, GRID * CELL + 40))
    pygame.display.set_caption("Snake DQN")
    clock, font = pygame.time.Clock(), pygame.font.SysFont("monospace", 18)

    while not any(e.type == pygame.QUIT for e in pygame.event.get()):
        state, reward, done = env.step(policy(state))
        if done:
            print(f"game over, score {score}")
            state, score = env.reset(), 0
        else:
            score += reward
            best = max(best, score)

        screen.fill(BACK)
        for i, (r, c) in enumerate(env.snake):
            pygame.draw.rect(screen, BODY if i else HEAD, (c * CELL, r * CELL, CELL - 2, CELL - 2), border_radius=5)
        r, c = env.food
        pygame.draw.circle(screen, FOOD, (c * CELL + CELL // 2, r * CELL + CELL // 2), CELL // 2 - 3)
        screen.blit(font.render(f"score {score}   best {best}", True, TEXT), (8, GRID * CELL + 10))
        pygame.display.flip()
        clock.tick(args.fps)
    pygame.quit()


if __name__ == "__main__":
    main()
