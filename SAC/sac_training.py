import os
import time
import gym
import numpy as np  
np.bool8 = np.bool_
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d #引入高斯滤波器

from sac_agent import SACAgent  #引入SAC智能体类

scenario = 'Pendulum-v1'                    #引入倒立摆
env = gym.make(id = scenario)               #创建环境
STATE_DIM = env.observation_space.shape[0]  #状态维度
ACTION_DIM = env.action_space.shape[0]      #动作维度
MEMORY_SIZE = 1000000                       #经验回放池大小

agent = SACAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM, memo_capacity=MEMORY_SIZE,
                 alpha=3e-4, beta=3e-4, gamma=0.99, tau=0.005,
                 layer1_dim=64, layer2_dim=64, batch_size=256)   #TODO 智能体实例化 

NUM_EPISODES = 1000    #训练的总回合数
NUM_STEPS = 200        #每回合的最大步数

#The directory to save the trained model
current_path = os.path.dirname(os.path.realpath(__file__)) #获取当前脚本所在的目录
model = current_path + '/model/'  #模型保存路径
timestamp = time.strftime("%Y%m%d-%H%M%S")  #生成时间戳
os.makedirs(model, exist_ok=True)

REWARD_BUFFER = []  #奖励记录列表，方便后续分析和可视化
best_reward = env.reward_range[0]  #初始化最佳奖励为环境的最小奖励值
PLOT_REWARD = True  #是否绘制奖励曲线

for episode_i in range(NUM_EPISODES):
    state,others = env.reset()  #重置环境，获取初始状态
    episode_reward = 0   #累计奖励初始化 

    for step in range(NUM_STEPS):
        action = agent.get_action(state)  #TODO 智能体选择动作
        next_state, reward, done, trunc, info = env.step(action)  #执行动作，获取下一个状态、奖励和是否结束
        agent.add_memo(state, action, reward, next_state, done)  #存储经验到回放池

        agent.update()  #智能体更新参数 #TODO
        state = next_state  #状态更新
        episode_reward += reward  #累计奖励

        if done:  #如果回合结束，跳出循环
            break
    REWARD_BUFFER.append(episode_reward)  #记录每回合的奖励,方便以后有使用
    avg_reward = np.mean(REWARD_BUFFER)  #计算最近回合的平均奖励

    #保存模型
    if avg_reward > best_reward:  #TODO 根据实际情况设置保存模型的条件
        best_reward = avg_reward
        torch.save(agent.actor.state_dict(),model + f'sac_actor_{timestamp}.pth' )  #TODO 智能体保存模型
        print(f"...saving model with best reward:{best_reward} ")

    print(f"Episode: {episode_i}, Reward: {episode_reward:.1f}, avg_reward: {avg_reward:.1f}")

env.close()  #关闭环境

#奖励可视化

if PLOT_REWARD:
    plt.plot(np.arange(len(REWARD_BUFFER)), REWARD_BUFFER, color = 'purple',alpha = 0.5, label='Reward per Episode') #绘制奖励曲线
    plt.plot(np.arange(len(REWARD_BUFFER)), gaussian_filter1d(REWARD_BUFFER, sigma=5), color='red', label='Smoothed Reward',linewidth=2)  #绘制平滑奖励曲线
    plt.title('reward')
    plt.xlabel('Episode')  #设置x轴标签
    plt.ylabel('Reward')  #设置y轴标签
    plt.savefig(f"Reward-{scenario}-{timestamp}.png",format = 'png')  #保存奖励图像
    plt.show()  #显示奖励图像


