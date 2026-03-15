from snake.envs.snake_env import SnakeEnv
from snake.agents.dqn.agent import DQNAgent
import torch 

env = SnakeEnv()
agent = DQNAgent()

episodes = 500


for ep in range(episodes):
    state = env.reset()
    total_reward = 0 


    while True:
        action = agent.act(state)
        next_state,reward,done = env.step(action)

        agent.remeber(state,action,reward,next_state,done)

        agent.train_step()
        state = next_state
        total_reward+=reward


        if done:
            
            break

        if ep%50==0:
            print(f"episode{ep}|Score:{total_reward:.1f}| Epsilon:{agent.epsilon:.3f}")
        
        
        
torch.save(agent.online_net.state_dict(), "snake_dqn.pth")
print("Model Saved")