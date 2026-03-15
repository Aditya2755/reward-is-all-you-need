import torch 
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self,state_size=11,action_size=3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_size,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Linear(256,action_size))


    def forward(self,x):
        return self.net(x)




