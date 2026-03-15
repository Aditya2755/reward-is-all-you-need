## Snake DQN Experiment

This folder contains a **vanilla DQN agent** that learns to play a simple Snake game. The goal of the broader project is to run **RL experiments across different domains** (games and later real‑world‑style tasks); Snake is the first testbed where we got the full loop working end‑to‑end.

### Environment

- **Grid**: \(20 \times 20\) board (`GRID = 20` in `envs/snake_env.py`).
- **State**: the environment exposes an **11‑dimensional feature vector**:
  - 3 bits of **danger information**:
    - danger straight ahead
    - danger to the right
    - danger to the left  
    (each is 1 if the next cell in that direction would be wall or snake body, else 0)
  - 4 bits encoding the **current movement direction** (one‑hot over up, right, down, left).
  - 4 bits encoding the **food position relative to the head**:
    - food above / below the head
    - food left / right of the head.
- **Actions**:
  - `0` – go straight,
  - `1` – turn right,
  - `2` – turn left.
- **Rewards**:
  - `+1` for eating food,
  - `0` for a normal move,
  - `-1` when the snake dies (collision with wall or its own body).

### DQN and Bellman update

The DQN agent in `agents/dqn/agent.py` uses:

- **Q‑network** (`q_network.py`): a small MLP
  - Input size = 11 (state features)
  - Hidden layers: 256 → 256 with ReLU
  - Output size = 3 (Q‑values for the 3 actions).
- **Replay buffer** (`replay_buffer.py`) to sample batches of past transitions.
- **Target network**: a copy of the online Q‑network, updated every fixed number of steps.

For each sampled transition \((s, a, r, s', \text{done})\), we compute targets using the **Bellman equation**:

\[
Q_{\text{target}}(s, a) = r + \gamma \cdot \max_{a'} Q_{\text{target\_net}}(s', a') \cdot (1 - \text{done})
\]

where:

- \(\gamma = 0.99\) is the discount factor,
- `done` is 1 if the episode ended at \(s'\); in that case the future term is zeroed out.

The online network predicts \(Q_{\text{online}}(s, a)\), and we minimize **MSE loss** between `current_q` and `target_q`.

### Training loop

Training is implemented in `agents/dqn/train.py`:

- Run for a fixed number of **episodes**.
- At each step:
  - select an action with **epsilon‑greedy** exploration:
    - with probability \(\epsilon\), take a random action;
    - otherwise, take `argmax_a Q_online(s, a)`.
  - step the environment to get \((s', r, \text{done})\),
  - store the transition in the replay buffer,
  - sample a mini‑batch once the buffer is big enough and perform a DQN update.
- \(\epsilon\) decays over time from 1.0 down to a small floor (e.g. 0.01), so training starts very exploratory and gradually becomes more exploitative.
- Every `target_update_freq` steps, the target network is synced with the online network.

At the end of training we save the learned weights to a `.pth` file (see `train.py`). You can place your best checkpoint under `snake/weights/` (e.g. `dqn_ep1000.pth`) to keep results organized.

### Playing with the trained agent

`agents/dqn/play.py` loads a trained checkpoint and runs a live Snake game using **pygame**:

- The agent uses the current state from `SnakeEnv`,
- passes it through the trained Q‑network,
- picks the action with the highest Q‑value,
- and renders the snake, food, and score in a small window.

Visual artifact:

- **GIF demo** (quick preview):  
  ![Snake DQN Demo](assets/demo.gif)

This setup gives you a clean, reproducible RL experiment for Snake, and a template for future experiments in other domains.

