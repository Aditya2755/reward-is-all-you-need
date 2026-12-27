# How the snake learns

A DQN (Deep Q-Network) agent that learns Snake on a 20 × 20 board.

## What it sees

Not the whole board, only 11 numbers, each 0 or 1:

| Numbers | Meaning |
|---|---|
| 3 | is there danger straight ahead, to the right, to the left? |
| 4 | which way am I moving? |
| 4 | is the food above, below, left or right of my head? |

## What it can do

Go straight, turn right, or turn left.

## What it is rewarded for

| Event | Reward |
|---|---|
| eats food | +1 |
| hits a wall or itself | -1 |
| anything else | 0 |

## How it learns

A small network (11 → 256 → 256 → 3) guesses how much future reward each move will bring. That guess is called $Q(s, a)$: the value of move $a$ in situation $s$.

After each move, the guess is pulled towards a better one, using the **Bellman equation**:

$$
Q_{\text{new}}(s, a) = r + \gamma \, \max_{a'} Q(s', a')
$$

In words: *the reward I just got, plus the best I expect from here on.*

- $r$ is the reward, and $s'$ is the situation after the move.
- $\gamma = 0.99$ makes later rewards count a little less.
- If the snake died, there is no future, so the second part is zero.

Three tricks keep this stable:

- **Replay buffer:** learn from a random mix of old moves, not only the latest one.
- **Target network:** a copy of the network makes the $Q(s', a')$ guess. It is updated every 100 steps, so the goal doesn't move all the time.
- **Exploration:** the snake starts with random moves only. The share of random moves (epsilon) falls to 1% after about 900 learning steps.

## What it can't do

The snake only sees one cell ahead, so it can't tell when it is about to trap itself. In 200 test games, **every single one** ended with no safe move left: 186 times it hit its own body and 14 times a wall. It never died from a simple mistake. Seeing more of the board is the clear next step.

## Commands

Run these from the main folder of the repo:

```bash
python -m snake.agents.dqn.play --fps 25
python -m snake.agents.dqn.evaluate --games 500
python -m snake.agents.dqn.train --episodes 500 --seed 1   # saves snake/weights/my_snake.pth
python -m snake.agents.dqn.play --weights snake/weights/my_snake.pth
python -m snake.make_gif
```
