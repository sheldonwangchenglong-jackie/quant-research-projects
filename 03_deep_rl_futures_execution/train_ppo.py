#!/usr/bin/env python3
"""
深度强化学习期货执行 - PPO训练脚本
使用近端策略优化（PPO）算法优化期货执行策略

作者：王成龙 (Chenglong Wang)
创建时间：2026-03-05
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from collections import deque
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta
import seaborn as sns
import os

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

class FuturesExecutionEnv(gym.Env):
    """期货执行环境"""
    
    def __init__(self, 
                 initial_price=100.0,
                 target_quantity=10000,
                 time_horizon=100,
                 volatility=0.02,
                 market_impact_coef=0.001,
                 inventory_risk_coef=0.0001,
                 price_trend=0.0):
        """
        初始化期货执行环境
        
        参数:
        ----------
        initial_price : float
            初始期货价格
        target_quantity : int
            目标执行数量
        time_horizon : int
            时间步长
        volatility : float
            价格波动率
        market_impact_coef : float
            市场影响系数
        inventory_risk_coef : float
            库存风险系数
        price_trend : float
            价格趋势（每日）
        """
        super(FuturesExecutionEnv, self).__init__()
        
        # 环境参数
        self.initial_price = initial_price
        self.target_quantity = target_quantity
        self.time_horizon = time_horizon
        self.volatility = volatility
        self.market_impact_coef = market_impact_coef
        self.inventory_risk_coef = inventory_risk_coef
        self.price_trend = price_trend
        
        # 状态空间：[剩余时间, 剩余数量, 当前价格, 平均执行价格, VWAP基准]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0]),
            high=np.array([1, 1, np.inf, np.inf, np.inf]),
            dtype=np.float32
        )
        
        # 动作空间：执行比例 [0, 1]
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )
        
        # 重置环境
        self.reset()
    
    def reset(self, seed=None, options=None):
        """重置环境"""
        super().reset(seed=seed)
        
        # 初始化状态
        self.current_step = 0
        self.remaining_time = self.time_horizon
        self.remaining_quantity = self.target_quantity
        self.current_price = self.initial_price
        self.executed_quantity = 0
        self.total_cost = 0.0
        self.execution_prices = []
        self.price_history = [self.current_price]
        
        # 计算VWAP基准
        self.generate_vwap_benchmark()
        
        # 初始状态
        state = self._get_state()
        
        return state, {}
    
    def generate_vwap_benchmark(self):
        """生成VWAP基准价格路径"""
        self.benchmark_prices = [self.initial_price]
        
        for t in range(1, self.time_horizon + 1):
            price_change = np.random.randn() * self.volatility + self.price_trend
            new_price = self.benchmark_prices[-1] * np.exp(price_change)
            self.benchmark_prices.append(new_price)
        
        # 计算VWAP基准
        self.vwap_benchmark = np.average(self.benchmark_prices[1:])
    
    def _get_state(self):
        """获取当前状态"""
        # 归一化状态
        normalized_time = self.remaining_time / self.time_horizon
        normalized_quantity = self.remaining_quantity / self.target_quantity
        
        # 平均执行价格（如果没有执行，使用当前价格）
        if len(self.execution_prices) > 0:
            avg_execution_price = np.mean(self.execution_prices)
        else:
            avg_execution_price = self.current_price
        
        state = np.array([
            normalized_time,
            normalized_quantity,
            self.current_price,
            avg_execution_price,
            self.vwap_benchmark
        ], dtype=np.float32)
        
        return state
    
    def step(self, action):
        """执行一步"""
        # 确保动作在有效范围内
        execution_ratio = np.clip(action[0], 0.0, 1.0)
        
        # 计算执行数量
        max_executable = self.remaining_quantity
        execution_quantity = int(execution_ratio * max_executable)
        
        # 如果剩余时间不多，强制执行剩余数量
        if self.remaining_time <= 1 and self.remaining_quantity > 0:
            execution_quantity = self.remaining_quantity
        
        # 计算市场影响
        market_impact = self.market_impact_coef * execution_quantity / max(1, self.target_quantity)
        execution_price = self.current_price * (1 + market_impact)
        
        # 更新状态
        self.executed_quantity += execution_quantity
        self.remaining_quantity -= execution_quantity
        self.total_cost += execution_price * execution_quantity
        
        # 记录执行价格
        if execution_quantity > 0:
            self.execution_prices.extend([execution_price] * execution_quantity)
        
        # 更新价格（模拟市场波动）
        price_change = np.random.randn() * self.volatility + self.price_trend
        self.current_price *= np.exp(price_change)
        self.price_history.append(self.current_price)
        
        # 更新时间
        self.current_step += 1
        self.remaining_time -= 1
        
        # 获取新状态
        next_state = self._get_state()
        
        # 计算奖励
        reward = self._calculate_reward(execution_quantity, execution_price)
        
        # 检查是否结束
        done = (self.remaining_quantity <= 0) or (self.remaining_time <= 0)
        
        # 额外信息
        info = {
            'execution_quantity': execution_quantity,
            'execution_price': execution_price,
            'market_impact': market_impact,
            'remaining_quantity': self.remaining_quantity,
            'total_cost': self.total_cost
        }
        
        return next_state, reward, done, False, info
    
    def _calculate_reward(self, execution_quantity, execution_price):
        """计算奖励函数"""
        if execution_quantity == 0:
            return 0.0
        
        # 1. 执行成本惩罚（相对于VWAP）
        vwap_penalty = -(execution_price - self.vwap_benchmark) / self.vwap_benchmark
        
        # 2. 市场影响惩罚
        impact_penalty = -self.market_impact_coef * execution_quantity / self.target_quantity
        
        # 3. 库存风险惩罚（持有未执行头寸的风险）
        inventory_penalty = -self.inventory_risk_coef * self.remaining_quantity / self.target_quantity
        
        # 4. 进度奖励（鼓励按时完成）
        progress_reward = execution_quantity / self.target_quantity
        
        # 5. 时间惩罚（鼓励早期执行）
        time_penalty = -0.01 * (self.current_step / self.time_horizon)
        
        # 组合奖励
        reward = (
            10.0 * vwap_penalty +
            5.0 * impact_penalty +
            2.0 * inventory_penalty +
            3.0 * progress_reward +
            time_penalty
        )
        
        return reward
    
    def render(self):
        """渲染环境状态"""
        print(f"Step: {self.current_step}/{self.time_horizon}")
        print(f"Remaining: {self.remaining_quantity}/{self.target_quantity}")
        print(f"Current Price: {self.current_price:.2f}")
        print(f"VWAP Benchmark: {self.vwap_benchmark:.2f}")
        print(f"Total Cost: {self.total_cost:.2f}")
        print(f"Avg Execution Price: {np.mean(self.execution_prices) if self.execution_prices else 0:.2f}")
        print("-" * 40)

class ActorNetwork(nn.Module):
    """策略网络（Actor）"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.sigma = nn.Linear(hidden_dim, action_dim)
        
        # 初始化参数
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state):
        features = self.network(state)
        mu = torch.tanh(self.mu(features))  # 输出在[-1, 1]之间
        sigma = F.softplus(self.sigma(features)) + 1e-4  # 确保正值
        
        return mu, sigma
    
    def get_action(self, state):
        """采样动作"""
        mu, sigma = self.forward(state)
        dist = Normal(mu, sigma)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        # 将动作限制在[0, 1]范围内
        action = torch.sigmoid(action)
        
        return action, log_prob
    
    def evaluate(self, state, action):
        """评估动作的概率"""
        mu, sigma = self.forward(state)
        dist = Normal(mu, sigma)
        
        # 将动作转换回原始空间
        action_original = torch.logit(action.clamp(1e-6, 1-1e-6))
        
        log_prob = dist.log_prob(action_original)
        entropy = dist.entropy()
        
        return log_prob, entropy

class CriticNetwork(nn.Module):
    """价值网络（Critic）"""
    
    def __init__(self, state_dim, hidden_dim=256):
        super(CriticNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 初始化参数
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.0)
            nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state):
        return self.network(state)

class PPOAgent:
    """PPO智能体"""
    
    def __init__(self, 
                 state_dim,
                 action_dim,
                 lr_actor=3e-4,
                 lr_critic=1e-3,
                 gamma=0.99,
                 gae_lambda=0.95,
                 clip_epsilon=0.2,
                 entropy_coef=0.01,
                 value_coef=0.5,
                 max_grad_norm=0.5):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        
        # 网络
        self.actor = ActorNetwork(state_dim, action_dim)
        self.critic = CriticNetwork(state_dim)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # 经验缓冲区
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        
    def select_action(self, state):
        """选择动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            action, log_prob = self.actor.get_action(state_tensor)
            value = self.critic(state_tensor)
        
        return action.squeeze().numpy(), log_prob.item(), value.item()
    
    def store_transition(self, state, action, log_prob, value, reward, done):
        """存储转移"""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)
    
    def compute_advantages(self):
        """计算优势函数"""
        advantages = np.zeros_like(self.rewards, dtype=np.float32)
        returns = np.zeros_like(self.rewards, dtype=np.float32)
        
        # 计算GAE
        last_advantage = 0
        last_value = 0
        
        for t in reversed(range(len(self.rewards))):
            if t == len(self.rewards) - 1:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = self.values[t + 1]
            
            delta = self.rewards[t] + self.gamma * next_value * next_non_terminal - self.values[t]
            advantages[t] = delta + self.gamma * self.gae_lambda * next_non_terminal * last_advantage
            last_advantage = advantages[t]
        
        # 计算回报
        returns = advantages + self.values
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update(self, batch_size=64, epochs=10):
        """更新网络"""
        if len(self.states) < batch_size:
            return
        
        # 转换为张量
        states = torch.FloatTensor(np.array(self.states))
        actions = torch.FloatTensor(np.array(self.actions))
        old_log_probs = torch.FloatTensor(np.array(self.log_probs))
        values = torch.FloatTensor(np.array(self.values))
        
        # 计算优势和回报
        advantages, returns = self.compute_advantages()
        advantages = torch.FloatTensor(advantages)
        returns = torch.FloatTensor(returns)
        
        # 多轮更新
        for _ in range(epochs):
            # 随机打乱
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            # 小批量更新
            for start in range(0, len(states), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # 计算新策略的概率
                new_log_probs, entropy = self.actor.evaluate(batch_states, batch_actions)
                
                # 策略比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # 裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()
                
                # 价值损失
                new_values = self.critic(batch_states).squeeze()
                critic_loss = F.mse_loss(new_values, batch_returns)
                
                # 总损失
                total_loss = actor_loss + self.value_coef * critic_loss
                
                # 反向传播
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                
                # 更新参数
                self.actor_optimizer.step()
                self.critic_optimizer.step()
        
        # 清空缓冲区
        self.clear_buffer()
    
    def clear_buffer(self):
        """清空经验缓冲区"""
        self.states = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'actor_state_dict': self