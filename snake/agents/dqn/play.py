import os
import torch
import pygame
from snake.envs.snake_env import SnakeEnv
from snake.agents.dqn.q_network import QNetwork

CELL = 20
GRID = 20
BLACK  = (0, 0, 0)
WHITE  = (255, 255, 255)
GREEN  = (0, 200, 0)
RED    = (200, 0, 0)
GRAY   = (40, 40, 40)

# load trained network
env = SnakeEnv()
net = QNetwork()

weights_path = os.path.join(os.path.dirname(__file__), "..", "..", "weights", "dqn_ep1000.pth")
net.load_state_dict(torch.load(weights_path, map_location="cpu"))
net.eval()

pygame.init()
screen = pygame.display.set_mode((GRID * CELL, GRID * CELL + 40))
pygame.display.set_caption("Snake DQN - Live")
clock  = pygame.time.Clock()
font   = pygame.font.SysFont("monospace", 16)

state = env.reset()
score = 0

while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()

    state_t = torch.FloatTensor(state).unsqueeze(0)
    with torch.no_grad():
        action = net(state_t).argmax().item()

    state, reward, done = env.step(action)
    score += reward

    screen.fill(BLACK)

    for i, (r, c) in enumerate(env.snake):
        color = WHITE if i == 0 else GREEN
        pygame.draw.rect(screen, color, (c*CELL, r*CELL, CELL-1, CELL-1))

    fr, fc = env.food
    pygame.draw.rect(screen, RED, (fc*CELL, fr*CELL, CELL-1, CELL-1))

    text = font.render(f"score: {int(score)}", True, GRAY)
    screen.blit(text, (4, GRID*CELL + 10))

    pygame.display.flip()
    clock.tick(10)  # 10 fps — slow enough to watch

    if done:
        print(f"Game over. Score: {int(score)}")
        state = env.reset()  
        score = 0