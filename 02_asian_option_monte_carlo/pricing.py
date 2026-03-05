#!/usr/bin/env python3
"""
亚式期权蒙特卡洛定价
使用蒙特卡洛模拟为亚式期权定价，支持多种平均类型和方差减少技术

作者：王成龙 (Chenglong Wang)
创建时间：2026-03-05
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, t
from scipy.optimize import brentq
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta
import seaborn as sns
from tqdm import tqdm

# 设置随机种子
SEED = 42
np.random.seed(SEED)

class AsianOptionPricer:
    """亚式期权定价器"""
    
    def __init__(self, S0=100, K=100, T=1.0, r=0.05, sigma=0.2, 
                 option_type='call', averaging_type='arithmetic'):
        """
        初始化参数
        
        参数:
        ----------
        S0 : float
            初始股价
        K : float
            执行价格
        T : float
            到期时间（年）
        r : float
            无风险利率
        sigma : float
            波动率
        option_type : str
            期权类型：'call'（看涨）或 'put'（看跌）
        averaging_type : str
            平均类型：'arithmetic'（算术平均）或 'geometric'（几何平均）
        """
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.option_type = option_type.lower()
        self.averaging_type = averaging_type.lower()
        
        # 验证参数
        assert self.option_type in ['call', 'put'], "option_type 必须是 'call' 或 'put'"
        assert self.averaging_type in ['arithmetic', 'geometric'], "averaging_type 必须是 'arithmetic' 或 'geometric'"
        
    def black_scholes_price(self):
        """计算标准欧式期权的Black-Scholes价格（用于比较）"""
        d1 = (np.log(self.S0 / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T))
        d2 = d1 - self.sigma * np.sqrt(self.T)
        
        if self.option_type == 'call':
            price = self.S0 * norm.cdf(d1) - self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
        else:  # put
            price = self.K * np.exp(-self.r * self.T) * norm.cdf(-d2) - self.S0 * norm.cdf(-d1)
        
        return price
    
    def geometric_asian_closed_form(self):
        """几何平均亚式期权的闭式解（用于验证）"""
        # 几何平均的调整参数
        sigma_g = self.sigma / np.sqrt(3)
        b_g = 0.5 * (self.r - 0.5 * self.sigma**2 + sigma_g**2)
        
        d1_g = (np.log(self.S0 / self.K) + (b_g + 0.5 * sigma_g**2) * self.T) / (sigma_g * np.sqrt(self.T))
        d2_g = d1_g - sigma_g * np.sqrt(self.T)
        
        if self.option_type == 'call':
            price = self.S0 * np.exp((b_g - self.r) * self.T) * norm.cdf(d1_g) - self.K * np.exp(-self.r * self.T) * norm.cdf(d2_g)
        else:  # put
            price = self.K * np.exp(-self.r * self.T) * norm.cdf(-d2_g) - self.S0 * np.exp((b_g - self.r) * self.T) * norm.cdf(-d1_g)
        
        return price
    
    def generate_paths(self, n_paths=100000, n_steps=252, method='standard'):
        """
        生成股价路径
        
        参数:
        ----------
        n_paths : int
            模拟路径数量
        n_steps : int
            时间步数
        method : str
            模拟方法：'standard'（标准）或 'antithetic'（对偶变量）
        
        返回:
        ----------
        paths : ndarray
            股价路径 [n_paths, n_steps+1]
        """
        dt = self.T / n_steps
        
        if method == 'standard':
            # 标准蒙特卡洛
            z = np.random.randn(n_paths, n_steps)
            paths = np.zeros((n_paths, n_steps + 1))
            paths[:, 0] = self.S0
            
            for t in range(1, n_steps + 1):
                paths[:, t] = paths[:, t-1] * np.exp(
                    (self.r - 0.5 * self.sigma**2) * dt + 
                    self.sigma * np.sqrt(dt) * z[:, t-1]
                )
                
        elif method == 'antithetic':
            # 对偶变量法（方差减少）
            n_pairs = n_paths // 2
            z = np.random.randn(n_pairs, n_steps)
            
            paths = np.zeros((n_paths, n_steps + 1))
            paths[:n_pairs, 0] = self.S0
            paths[n_pairs:, 0] = self.S0
            
            for t in range(1, n_steps + 1):
                # 正路径
                paths[:n_pairs, t] = paths[:n_pairs, t-1] * np.exp(
                    (self.r - 0.5 * self.sigma**2) * dt + 
                    self.sigma * np.sqrt(dt) * z[:, t-1]
                )
                # 对偶路径
                paths[n_pairs:, t] = paths[n_pairs:, t-1] * np.exp(
                    (self.r - 0.5 * self.sigma**2) * dt - 
                    self.sigma * np.sqrt(dt) * z[:, t-1]
                )
        
        return paths
    
    def calculate_average(self, paths):
        """计算路径平均值"""
        if self.averaging_type == 'arithmetic':
            # 算术平均
            averages = np.mean(paths[:, 1:], axis=1)  # 排除初始价格
        else:  # geometric
            # 几何平均
            averages = np.exp(np.mean(np.log(paths[:, 1:]), axis=1))
        
        return averages
    
    def calculate_payoff(self, averages):
        """计算期权收益"""
        if self.option_type == 'call':
            payoffs = np.maximum(averages - self.K, 0)
        else:  # put
            payoffs = np.maximum(self.K - averages, 0)
        
        return payoffs
    
    def monte_carlo_price(self, n_paths=100000, n_steps=252, 
                          method='standard', control_variate=False):
        """
        蒙特卡洛定价
        
        参数:
        ----------
        n_paths : int
            模拟路径数量
        n_steps : int
            时间步数
        method : str
            模拟方法：'standard'（标准）或 'antithetic'（对偶变量）
        control_variate : bool
            是否使用控制变量法（几何平均作为控制变量）
        
        返回:
        ----------
        price : float
            期权价格
        std_error : float
            标准误差
        confidence_interval : tuple
            95%置信区间
        """
        print(f"运行蒙特卡洛模拟: {n_paths:,} 条路径, {n_steps} 步, 方法: {method}")
        
        # 生成路径
        paths = self.generate_paths(n_paths, n_steps, method)
        
        # 计算平均值
        averages = self.calculate_average(paths)
        
        # 计算收益
        payoffs = self.calculate_payoff(averages)
        
        if control_variate and self.averaging_type == 'arithmetic':
            # 控制变量法：使用几何平均价格作为控制变量
            geometric_averages = np.exp(np.mean(np.log(paths[:, 1:]), axis=1))
            geometric_payoffs = self.calculate_payoff(geometric_averages)
            
            # 几何平均的闭式解
            geometric_price = self.geometric_asian_closed_form()
            
            # 计算协方差
            cov = np.cov(payoffs, geometric_payoffs)[0, 1]
            var_control = np.var(geometric_payoffs)
            
            # 最优控制变量系数
            beta = cov / var_control if var_control > 0 else 0
            
            # 调整收益
            adjusted_payoffs = payoffs - beta * (geometric_payoffs - geometric_price)
            
            # 计算价格
            price = np.exp(-self.r * self.T) * np.mean(adjusted_payoffs)
            std_error = np.exp(-self.r * self.T) * np.std(adjusted_payoffs) / np.sqrt(n_paths)
            
        else:
            # 标准蒙特卡洛
            price = np.exp(-self.r * self.T) * np.mean(payoffs)
            std_error = np.exp(-self.r * self.T) * np.std(payoffs) / np.sqrt(n_paths)
        
        # 置信区间
        confidence_interval = (
            price - 1.96 * std_error,
            price + 1.96 * std_error
        )
        
        return price, std_error, confidence_interval
    
    def calculate_greeks(self, n_paths=50000, n_steps=252, method='standard'):
        """计算希腊字母（使用有限差分法）"""
        print("计算希腊字母...")
        
        # Delta
        delta_S = 0.01 * self.S0
        pricer_up = AsianOptionPricer(
            S0=self.S0 + delta_S, K=self.K, T=self.T, r=self.r,
            sigma=self.sigma, option_type=self.option_type,
            averaging_type=self.averaging_type
        )
        pricer_down = AsianOptionPricer(
            S0=self.S0 - delta_S, K=self.K, T=self.T, r=self.r,
            sigma=self.sigma, option_type=self.option_type,
            averaging_type=self.averaging_type
        )
        
        price_up, _, _ = pricer_up.monte_carlo_price(n_paths, n_steps, method)
        price_down, _, _ = pricer_down.monte_carlo_price(n_paths, n_steps, method)
        delta = (price_up - price_down) / (2 * delta_S)
        
        # Gamma
        price_current, _, _ = self.monte_carlo_price(n_paths, n_steps, method)
        gamma = (price_up - 2 * price_current + price_down) / (delta_S**2)
        
        # Vega
        delta_sigma = 0.01
        pricer_vega_up = AsianOptionPricer(
            S0=self.S0, K=self.K, T=self.T, r=self.r,
            sigma=self.sigma + delta_sigma, option_type=self.option_type,
            averaging_type=self.averaging_type
        )
        price_vega_up, _, _ = pricer_vega_up.monte_carlo_price(n_paths, n_steps, method)
        vega = (price_vega_up - price_current) / delta_sigma
        
        # Theta
        delta_T = 1/365  # 1天
        pricer_theta = AsianOptionPricer(
            S0=self.S0, K=self.K, T=self.T - delta_T, r=self.r,
            sigma=self.sigma, option_type=self.option_type,
            averaging_type=self.averaging_type
        )
        price_theta, _, _ = pricer_theta.monte_carlo_price(n_paths, n_steps, method)
        theta = (price_theta - price_current) / delta_T
        
        # Rho
        delta_r = 0.01
        pricer_rho_up = AsianOptionPricer(
            S0=self.S0, K=self.K, T=self.T, r=self.r + delta_r,
            sigma=self.sigma, option_type=self.option_type,
            averaging_type=self.averaging_type
        )
        price_rho_up, _, _ = pricer_rho_up.monte_carlo_price(n_paths, n_steps, method)
        rho = (price_rho_up - price_current) / delta_r
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta,
            'rho': rho
        }
    
    def convergence_analysis(self, max_paths=100000, step_size=5000):
        """收敛性分析"""
        print("进行收敛性分析...")
        
        n_paths_list = list(range(step_size, max_paths + 1, step_size))
        prices = []
        std_errors = []
        
        for n_paths in tqdm(n_paths_list):
            price, std_error, _ = self.monte_carlo_price(
                n_paths=n_paths, n_steps=252, method='standard'
            )
            prices.append(price)
            std_errors.append(std_error)
        
        return n_paths_list, prices, std_errors

class RiskAnalysis:
    """风险分析"""
    
    def __init__(self, pricer):
        self.pricer = pricer
    
    def value_at_risk(self, n_paths=10000, n_steps=252, confidence_level=0.95):
        """计算风险价值（VaR）"""
        paths = self.pricer.generate_paths(n_paths, n_steps, 'standard')
        averages = self.pricer.calculate_average(paths)
        payoffs = self.pricer.calculate_payoff(averages)
        discounted_payoffs = np.exp(-self.pricer.r * self.pricer.T) * payoffs
        
        var = np.percentile(discounted_payoffs, (1 - confidence_level) * 100)
        return var
    
    def conditional_var(self, n_paths=10000, n_steps=252, confidence_level=0.95):
        """计算条件风险价值（CVaR）"""
        paths = self.pricer.generate_paths(n_paths, n_steps, 'standard')
        averages = self.pricer.calculate_average(paths)
        payoffs = self.pricer.calculate_payoff(averages)
        discounted_payoffs = np.exp(-self.pricer.r * self.pricer.T) * payoffs
        
        var = self.value_at_risk(n_paths, n_steps, confidence_level)
        cvar = discounted_payoffs[discounted_payoffs <= var].mean()
        return cvar
    
    def stress_test(self, scenarios):
        """压力测试"""
        results = {}
        
        for scenario_name, params in scenarios.items():
            pricer_scenario = AsianOptionPricer(**params)
            price, _, _ = pricer_scenario.monte_carlo_price(n_paths=50000)
            results[scenario_name] = price
        
        return results

def main():
    """主函数"""
    print("=" * 60)
    print("亚式期权蒙特卡洛定价")
    print("=" * 60)
    
    # 基本参数
    S0 = 100.0      # 初始股价
    K = 100.0       # 执行价格
    T = 1.0         # 到期时间（年）
    r = 0.05        # 无风险利率
    sigma = 0.2     # 波动率
    
    print(f"\n基本参数:")
    print(f"  初始股价 (S0): {S0}")
    print(f"  执行价格 (K): {K}")
    print(f"  到期时间 (T): {T} 年")
    print(f"  无风险利率 (r): {r:.1%}")
    print(f"  波动率 (σ): {sigma:.1%}")
    
    # 1. 算术平均亚式看涨期权
    print("\n" + "=" * 60)
    print("1. 算术平均亚式看涨期权定价")
    print("=" * 60)
    
    pricer_arithmetic = AsianOptionPricer(
        S0=S0, K=K, T=T, r=r, sigma=sigma,
        option_type='call', averaging_type='arithmetic'
    )
    
    # 标准蒙特卡洛
    print("\n标准蒙特卡洛:")
    price_std, std_error_std, ci_std = pricer_arithmetic.monte_carlo_price(
        n_paths=100000, n_steps=252, method='standard'
    )
    print(f"  价格: {price_std:.4f}")
    print(f"  标准误差: {std_error_std:.6f}")
    print(f"  95% 置信区间: ({ci_std[0]:.4f}, {ci_std[1]:.4f})")
    
    # 对偶变量法
    print("\n对偶变量法:")
    price_anti, std_error_anti, ci_anti = pricer_arithmetic.monte_carlo_price(
        n_paths=100000, n_steps=252, method='antithetic'
    )
    print(f"  价格: {price_anti:.4f}")
    print(f"  标准误差: {std_error_anti:.6f}")
    print(f"  方差减少: {(std_error_std**2 - std_error_anti**2) / std_error_std**2:.1%}")
    
    # 控制变量法
    print("\n控制变量法:")
    price_cv, std_error_cv, ci_cv = pricer_arithmetic.monte_carlo