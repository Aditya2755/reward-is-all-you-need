import numpy as np 
from collections import deque

GRID = 20 #20*20 grid 


class SnakeEnv:
    def reset(self):
        self.snake = deque([(10,10),(10,9),(10,8)])

        self.direction = (0,1) 
        self.food = self._place_food()
        self.done = False
        return self._get_state()


    def _place_food(self):
        while True:
            pos = (np.random.randint(GRID),np.random.randint(GRID))
            if pos not in self.snake:
                return pos

    def step(self,action):
        # action: 0=straight , 1=right , 2=left 

        self.direction = self._turn(action)
        head = (self.snake[0][0]+self.direction[0],
        self.snake[0][1]+self.direction[1])

        #check death
        if (head[0]<0 or head[0]>=GRID or 
        head[1] <0 or head[1]>=GRID or 
        head in self.snake):
            self.done = True
            return self._get_state(),-1,True

        self.snake.appendleft(head)

        if head == self.food:
            self.food = self._place_food()
            reward = 1 
        else:
            self.snake.pop()
            reward = 0

        return self._get_state(), reward , False


    def _turn(self,action):
        dirs = [(-1,0),(0,1),(1,0),(0,-1)]
        idx = dirs.index(self.direction)
        if action ==0:return self.direction
        if action ==1 :return dirs[(idx+1)%4] # turns right 
        if action ==2 : return dirs[(idx-1)%4] # turns left 


    def _get_state(self):
        head = self.snake[0]
        dirs = [(-1,0),(0,1),(1,0),(0,-1)]
        idx = dirs.index(self.direction)


        def danger(d):
            nx = (head[0]+d[0],head[1]+d[1])
            return int(nx[0]<0 or nx[0]>=GRID or 
            nx[1]<0 or nx[1]>=GRID or nx in self.snake) 

        
        straight = dirs[idx]
        right = dirs[(idx+1)%4]
        left = dirs[(idx-1)%4]

        state = [
            danger(straight),danger(right),danger(left),
            int(self.direction==(-1,0)),int(self.direction==(0,1)),
            int(self.direction==(1,0)),int(self.direction==(0,-1)),
            int(self.food[0]<head[0]),int(self.food[0]>head[0]),
            int(self.food[1]<head[1]), int(self.food[1]>head[1])
        ]

        return np.array(state,dtype=np.float32)




env = SnakeEnv()
state = env.reset()
score = 0 

while True:
    action = np.random.randint(3)
    state,reward,done = env.step(action)
    score += reward 

    if done:
        print(f"Score:{score}")
        break