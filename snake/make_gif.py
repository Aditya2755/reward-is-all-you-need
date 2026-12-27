"""Make the demo GIF: random moves next to the trained agent.  python -m snake.make_gif"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from snake.agents.dqn.evaluate import load_policy, random_policy
from snake.envs.snake_env import GRID, SnakeEnv

CELL, PAD, TOP, BOTTOM, SS = 16, 20, 58, 44, 2  # SS: draw big, then shrink for smooth edges
SIDE = GRID * CELL
SIZE = (SIDE * 2 + PAD * 3, SIDE + TOP + BOTTOM)
BACK, BOARD, LINE = (13, 17, 23), (22, 27, 34), (48, 54, 61)
TEXT, MUTED, FOOD = (240, 246, 252), (139, 148, 158), (248, 81, 73)
HEAD, TAIL = np.array((126, 231, 135)), np.array((26, 92, 48))


def font(size):
    return ImageFont.load_default(size * SS)


def make_palette():
    """GIFs allow few colours, so pick exactly the ones we draw, plus their soft edges."""
    greens = [tuple(int(v) for v in HEAD + (TAIL - HEAD) * i / 31) for i in range(32)]
    mix = lambda a, b, t: tuple(round(x + (y - x) * t) for x, y in zip(a, b))
    colors = [BACK, BOARD, LINE] + greens
    colors += [mix(BOARD, c, t / 8) for c in (FOOD, greens[0], greens[16], greens[31]) for t in range(1, 9)]
    colors += [mix(BACK, c, t / 8) for c in (TEXT, MUTED) for t in range(1, 9)]
    im = Image.new("P", (1, 1))
    im.putpalette([v for c in colors for v in c])
    return im


def record(policy, seed, max_steps=5000):
    """Play one game and keep (snake, food, score) for every step."""
    np.random.seed(seed)
    env = SnakeEnv()
    state, score, frames = env.reset(), 0, []
    frames.append((list(env.snake), env.food, score))
    for _ in range(max_steps):
        state, reward, done = env.step(policy(state))
        if done:
            break
        score += reward
        frames.append((list(env.snake), env.food, score))
    return frames


def draw_board(d, x0, title, frame, note):
    snake, food, score = frame
    s = lambda *v: [int(i * SS) for i in v]
    d.text(s(x0, 18), title, font=font(18), fill=TEXT)
    d.text(s(x0 + SIDE, 18), f"score {score}", font=font(18), fill=TEXT, anchor="ra")
    d.rounded_rectangle(s(x0, TOP, x0 + SIDE, TOP + SIDE), 6 * SS, fill=BOARD, outline=LINE, width=SS)
    mid = lambda p: (x0 + p[1] * CELL + CELL / 2, TOP + p[0] * CELL + CELL / 2)
    fx, fy = mid(food)
    d.ellipse(s(fx - 6, fy - 6, fx + 6, fy + 6), fill=FOOD)
    n = len(snake)
    for i in range(n - 1, -1, -1):
        color = tuple(int(v) for v in HEAD + (TAIL - HEAD) * i / max(n - 1, 1))
        x, y = mid(snake[i])
        if i + 1 < n:
            d.line(s(x, y, *mid(snake[i + 1])), fill=color, width=12 * SS)
        d.ellipse(s(x - 5.75, y - 5.75, x + 5.75, y + 5.75), fill=color)
    hx, hy = mid(snake[0])
    dy, dx = snake[0][0] - snake[1][0], snake[0][1] - snake[1][1]
    for side in (-1, 1):
        ex, ey = hx + dx * 2 + dy * 3 * side, hy + dy * 2 + dx * 3 * side
        d.ellipse(s(ex - 1.5, ey - 1.5, ex + 1.5, ey + 1.5), fill=BACK)
    d.text(s(x0, TOP + SIDE + 12), note, font=font(14), fill=MUTED)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=36, help="which trained game to show")
    p.add_argument("--skip", type=int, default=2, help="keep one frame out of this many")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "assets" / "demo.gif")
    args = p.parse_args()

    trained = record(load_policy(), args.seed)
    games = [record(random_policy, 1000 + i) for i in range(400)]
    timeline = [(f, i + 1) for i, g in enumerate(games) for f in g + [g[-1]] * 6][: len(trained)]

    images = []
    picks = list(range(0, len(trained), args.skip)) + [len(trained) - 1] * 50
    for t in picks:
        im = Image.new("RGB", (SIZE[0] * SS, SIZE[1] * SS), BACK)
        d = ImageDraw.Draw(im)
        frame, game = timeline[t]
        draw_board(d, PAD, "Random moves", frame, f"game {game}")
        note = "game over" if t == len(trained) - 1 else "game 1, still alive"
        draw_board(d, PAD * 2 + SIDE, "After training", trained[t], note)
        images.append(im.resize(SIZE, Image.LANCZOS))

    palette = make_palette()
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    images[0].save(args.out, save_all=True, append_images=images[1:], duration=30, loop=0, optimize=True)
    print(f"{args.out}: {len(images)} frames, score {trained[-1][2]}, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
