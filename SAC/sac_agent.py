from torch.distributions import Normal
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Using device: {device}')

class ReplayMemory:
    def __init__(self, memo_capacity, state_dim, action_dim):
        self.memo_size = memo_capacity
        self.state_memo      = np.zeros((self.memo_size, state_dim))
        self.next_state_memo = np.zeros((self.memo_size, state_dim))
        self.action_memo     = np.zeros((self.memo_size, action_dim))
        self.reward_memo     = np.zeros(self.memo_size)
        self.done_memo       = np.zeros(self.memo_size)
        self.memo_counter = 0
    
    def add_memory(self, state, action, reward, next_state, done):
        index = self.memo_counter % self.memo_size  #取余数
        self.state_memo[index] = state
        self.action_memo[index] = action
        self.reward_memo[index] = reward
        self.next_state_memo[index] = next_state
        self.done_memo[index] = done

        self.memo_counter += 1

    def sample_memory(self, batch_size):
        current_size = min(self.memo_counter, self.memo_size)  #当前经验数量
        batch = np.random.choice(current_size, batch_size, replace=False)  #随机采样索引
        batch_state      = self.state_memo[batch]
        batch_action     = self.action_memo[batch]
        batch_reward     = self.reward_memo[batch]
        batch_next_state = self.next_state_memo[batch]
        batch_done       = self.done_memo[batch]

        return batch_state, batch_action, batch_reward, batch_next_state, batch_done
    
class CriticNetwork(nn.Module):
    def __init__(self, beta, state_dim, action_dim, fc1_dim, fc2_dim):
        super(CriticNetwork, self).__init__()
        self.state_dim  = state_dim
        self.action_dim = action_dim
        self.fc1_dim    = fc1_dim
        self.fc2_dim    = fc2_dim

        self.fc1 = nn.Linear(self.state_dim + self.action_dim, self.fc1_dim)
        self.fc2 = nn.Linear(self.fc1_dim, self.fc2_dim)    
        self.q   = nn.Linear(self.fc2_dim, 1)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)

    def forward(self, state, action):
        x = F.relu(self.fc1(torch.cat([state, action], dim=1)))  #状态和动作拼接后输入网络
        x = F.relu(self.fc2(x))
        q = self.q(x)

        return q

class ValueNetwork(nn.Module):
     def __init__(self, beta, state_dim, fc1_dim, fc2_dim):
        super(ValueNetwork, self).__init__()
        self.state_dim  = state_dim
        self.fc1_dim    = fc1_dim
        self.fc2_dim    = fc2_dim

        self.fc1 = nn.Linear(self.state_dim, self.fc1_dim)
        self.fc2 = nn.Linear(self.fc1_dim, self.fc2_dim)    
        self.v   = nn.Linear(self.fc2_dim, 1)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)

     def forward(self, state, ):
        x = F.relu(self.fc1(state))  #状态输入网络
        x = F.relu(self.fc2(x))
        v = self.v(x)

        return v
   
class ActorNetwork(nn.Module):
    def __init__(self, alpha, state_dim, action_dim, fc1_dim, fc2_dim, max_action):
        super(ActorNetwork, self).__init__()
        self.state_dim  = state_dim
        self.action_dim = action_dim
        self.fc1_dim    = fc1_dim
        self.fc2_dim    = fc2_dim
        self.max_action = max_action

        self.fc1 = nn.Linear(self.state_dim, self.fc1_dim) #a = pi(s)状态输入网络
        self.fc2 = nn.Linear(self.fc1_dim, self.fc2_dim)    
        self.mu  = nn.Linear(self.fc2_dim, self.action_dim)
        self.sigma = nn.Linear(self.fc2_dim, self.action_dim)

        self.optimizer = optim.Adam(self.parameters(), lr=alpha)

        self.tiny_positive = 1e-6  #防止sigma为0导致数值不稳定

    def forward(self, state):
        x = F.relu(self.fc1(state))  #状态输入网络
        x = F.relu(self.fc2(x))

        mu = torch.tanh(self.mu(x)) * self.max_action  #动作均值，经过tanh限制在[-max_action, max_action]范围内

        sigma = self.sigma(x)  #动作标准差
        sigma = F.softplus(sigma) + self.tiny_positive  #softplus函数是在x大于0时近似于线性函数，在小于0时接近于0的函数，在加上self.tiny_positive确保数值稳定，大于0
        sigma = torch.clamp(sigma, min = self.tiny_positive, max = 1.0)  #限制sigma的范围，防止过大导致数值不稳定

        return mu, sigma
    
    def sample_normal(self, state, reparameterize=True):  #重采样
        mu , sigma = self.forward(state)  #获取动作分布的均值和标准差
        probabilities = Normal(mu, sigma)  #创建正态分布对象
        if reparameterize:
            raw_action = probabilities.rsample()  #重参数化采样，允许梯度传播
        else:
            raw_action = probabilities.sample()  #普通采样，不允许梯度传播
        action = torch.tanh(raw_action)        #[-inf,inf] -> [-1,1]，将动作限制在[-1, 1]范围内
        scaled_action = action * self.max_action  #缩放动作到[-max_action, max_action]范围内
        log_prob = probabilities.log_prob(raw_action)  #log mu
        log_prob -= torch.log(1 - action.pow(2) + self.tiny_positive)  #修正log_prob，考虑tanh函数的影响
  
        if log_prob.dim() == 1:
            log_prob = log_prob.unsqueeze(0)  #升维
        log_prob = log_prob.sum(1, keepdim=True)  #对动作维度求和，得到每个样本的总log_prob

        return scaled_action, log_prob
    
class SACAgent:
    def __init__(self,state_dim, action_dim, memo_capacity,
                 alpha,beta,gamma,tau,
                 layer1_dim, layer2_dim,batch_size):
        self.gamma = gamma
        self.tau   = tau
        self.batch_size = batch_size
        self.memory = ReplayMemory(memo_capacity=memo_capacity, state_dim=state_dim, action_dim=action_dim)
        self.action_dim = action_dim
        self.critic_1 = CriticNetwork(beta=beta, state_dim=state_dim, action_dim=action_dim, 
                                      fc1_dim=layer1_dim, fc2_dim=layer2_dim).to(device)
        self.critic_2 = CriticNetwork(beta=beta, state_dim=state_dim, action_dim=action_dim, 
                                      fc1_dim=layer1_dim, fc2_dim=layer2_dim).to(device)
        self.value    = ValueNetwork(beta=beta, state_dim=state_dim,  
                                      fc1_dim=layer1_dim, fc2_dim=layer2_dim).to(device)
        self.target_value = ValueNetwork(beta=beta, state_dim=state_dim,  
                                      fc1_dim=layer1_dim, fc2_dim=layer2_dim).to(device)
        self.actor = ActorNetwork(alpha=alpha, state_dim=state_dim, action_dim=action_dim,
                                  fc1_dim=layer1_dim, fc2_dim=layer2_dim,max_action=2).to(device)    
    
    def get_action(self, state):
        state = torch.tensor(state, dtype=torch.float).to(device)
        action, _ = self.actor.sample_normal(state,reparameterize=False)  
        return action.cpu().detach().numpy()

    def add_memo(self, state, action, reward, next_state, done):
        self.memory.add_memory(state, action, reward, next_state, done)


    def update(self):
        if self.memory.memo_counter < self.batch_size:
            return  #经验不足，无法更新

        state, action, reward, next_state, done = self.memory.sample_memory(self.batch_size)

        state      = torch.tensor(state, dtype=torch.float).to(device)
        action     = torch.tensor(action, dtype=torch.float).to(device)
        reward     = torch.tensor(reward, dtype=torch.float).to(device)
        next_state = torch.tensor(next_state, dtype=torch.float).to(device)
        done       = torch.tensor(done, dtype=torch.bool).to(device)

        view = self.value(state).view(-1)  #当前状态的价值，view(-1)将其展平为一维张量

        with torch.no_grad():
            value = self.target_value(next_state).view(-1)  #目标值网络计算下一个状态的价值
            value[done] = 0.0  #如果done为True，表示回合结束，下一个状态的价值为0

        actions,log_prob = self.actor.sample_normal(state,reparameterize=False)  #从当前策略中采样动作和对应的log概率
        log_prob = log_prob.view(-1)  #将log概率展平为一维张量

        q1_new_policy = self.critic_1.forward(state, actions)  #使用Critic网络1评估新策略下的动作价值
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = torch.min(q1_new_policy, q2_new_policy).view(-1)  #取两个Critic网络评估值的最小值，view(-1)展平为一维张量
        self.value.optimizer.zero_grad()  #优化器梯度清零
        value_target = critic_value - log_prob  #计算Value网络的目标值，等于Critic评估值减去动作的log概率
        value_loss = 0.5 * F.mse_loss(view, value_target)  #计算Value网络的损失，使用均方误差损失函数
        value_loss.backward()  #反向传播计算梯度
        self.value.optimizer.step()  #更新Value网络的参数

        #update target value network
        for target_param, param in zip(self.target_value.parameters(), self.value.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)  #软更新目标值网络的参数

        #update actor network
        actions, log_prob = self.actor.sample_normal(state,reparameterize=True)  #从当前策略中采样动作和对应的log概率
        log_prob = log_prob.view(-1)  #将log概率展平为一维张量
        q1_new_policy = self.critic_1.forward(state, actions)  #使用Critic网络1评估新策略下的动作价值
        q2_new_policy = self.critic_2.forward(state, actions)  
        critic_value = torch.min(q1_new_policy, q2_new_policy).view(-1)  #取两个Critic网络评估值的最小值，view(-1)展平为一维张量


        actor_loss = log_prob - critic_value  #计算Actor网络的损失，等于动作的log概率减去Critic评估值
        actor_loss = torch.mean(actor_loss)  #取平均损失
        self.actor.optimizer.zero_grad()  #优化器梯度清零
        actor_loss.backward()  #反向传播计算梯度    
        self.actor.optimizer.step()  #更新Actor网络的参数


        # soft Q-function update
        with torch.no_grad():
            q_hat = reward + self.gamma * value  #计算Q函数的目标值，等于奖励加上折扣因子乘以下一个状态的价值
        
        q1_old_policy = self.critic_1.forward(state, action).view(-1)  #使用Critic网络1评估旧策略下的动作价值
        q2_old_policy = self.critic_2.forward(state, action).view(-1)
        
        critic_1_loss = F.mse_loss(q1_old_policy, q_hat)  #计算Critic网络1的损失，使用均方误差损失函数
        critic_2_loss = F.mse_loss(q2_old_policy, q_hat)  #计算Critic网络2的损失，使用均方误差损失函数
        
        self.critic_1.optimizer.zero_grad()  #优化器梯度清零
        critic_1_loss.backward()  #反向传播计算梯度
        self.critic_1.optimizer.step()  #更新Critic网络1的参数

        self.critic_2.optimizer.zero_grad()  #优化器梯度清零
        critic_2_loss.backward()  #反向传播计算梯度
        self.critic_2.optimizer.step()  #更新Critic网络2的参数  