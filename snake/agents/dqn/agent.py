import torch 
import torch.optim as optim  # optimizer 
import torch.nn.functional as F  # loss / activations 
import numpy as np 
from snake.agents.dqn.q_network import QNetwork
from snake.agents.dqn.replay_buffer import ReplayBuffer



class DQNAgent:

    def __init__(self):
        self.state_size = 11
        self.action_size = 3
        self.gamma= 0.99
        self.epsilon = 1.0 
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 64
        self.lr = 1e-3
        self.target_update_freq=100


        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        self.online_net = QNetwork().to(self.device)
        self.target_net = QNetwork().to(self.device)

        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()


        self.optimizer = optim.Adam(self.online_net.parameters(),lr=self.lr)

        self.memory = ReplayBuffer()

        self.steps = 0


    def act(self,state):
        if np.random.rand()<self.epsilon:
            return np. random.randint(self.action_size)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.online_net(state_t)
        return q_values.argmax().item() # best action 


    def remeber(self,state,action,reward,next_state,done):
        self.memory.push(state,action,reward,next_state,done)

    def train_step(self):
        if len(self.memory)<self.batch_size:
            return 


        states,actions,rewards,next_states,dones= self.memory.sample(self.batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)



        # this is current q values what the online net predicts for actions 
        current_q = self.online_net(states).gather(1,actions.unsqueeze(1)).squeeze(1)

        # target q values ::Belman equation

        # Q(s,a) = reward + gamma*max(Q(s',a')) * (1-done)
        #(1-done) zeros out future rward if episoded ended 


        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma*max_next_q*(1-dones)


        loss  = F.mse_loss(current_q,target_q)

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        # decay epsilon explroe less over time 
        self.epsilon = max(self.epsilon_min,self.epsilon*self.epsilon_decay)


        # sync target net periodically

        self.steps+=1

        if self.steps % self.target_update_freq ==0:
            self.target_net.load_state_dict(self.online_net.state_dict())





