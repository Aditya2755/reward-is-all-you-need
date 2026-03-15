## RL Experiments – Overview

This repo is a playground for **reinforcement learning experiments** across different domains — starting from classic games and later extending to more real‑world use cases.

The first experiment is a **DQN agent that learns to play Snake** using a compact hand‑crafted state representation and the Bellman equation for value updates.

- **Current experiments**
  - `snake/` – DQN on a simple 2D Snake environment

Once more projects are added (e.g. CartPole, Pong, real‑world tasks), each will live in its own top‑level folder similar to `snake/` with its own `README.md`, environment, agents, and assets.

### Snake experiment

The Snake experiment lives in `snake/` and contains:

- **`envs/snake_env.py`** – grid‑world Snake environment
- **`agents/dqn/`** – DQN agent, Q‑network, replay buffer, training and play scripts
- **`weights/`** – location for trained models (e.g. `dqn_ep1000.pth`)
- **`assets/`** – visual artifacts (gifs) of the trained agent

Visual demo:

![Snake DQN Demo](snake/assets/demo.gif)

For detailed explanation of the environment, state space, Bellman update, and training procedure, see `snake/README.md`.

