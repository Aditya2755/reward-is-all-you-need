# Reward Is All You Need

What can an agent learn from nothing but a reward? This repo is a set of small reinforcement learning experiments, written from scratch in PyTorch and short enough to read in one sitting.

## Snake

![Left: random moves die quickly. Right: the trained agent eats 68 pieces of food in one game](snake/assets/demo.gif)

Nobody tells the snake the rules. It gets **+1** for eating, **-1** for dying, and works out the rest.

| Player | Average score | Median | Best | Worst |
|---|---|---|---|---|
| **Trained agent** | **28.7** | 29 | 58 | 5 |
| Random moves | 0.16 | 0 | 2 | 0 |

*200 games each. Score is the food eaten. The game in the GIF is a strong one (68), picked from 40 recorded games.*

## Run it

```bash
git clone https://github.com/Aditya2755/reward-is-all-you-need.git
cd reward-is-all-you-need
pip install -r requirements.txt

python -m snake.agents.dqn.play       # watch the trained agent
python -m snake.agents.dqn.evaluate   # get the scores in the table
python -m snake.agents.dqn.train      # train your own from zero
```

## What's inside

| File | What it does |
|---|---|
| [`snake/envs/snake_env.py`](snake/envs/snake_env.py) | the game: what the snake sees, its moves and its reward |
| [`snake/agents/dqn/agent.py`](snake/agents/dqn/agent.py) | the DQN agent and its learning step |
| [`snake/agents/dqn/train.py`](snake/agents/dqn/train.py) | the training loop |
| [`snake/README.md`](snake/README.md) | how it works, step by step |

More experiments will get their own folder next to `snake/`.
