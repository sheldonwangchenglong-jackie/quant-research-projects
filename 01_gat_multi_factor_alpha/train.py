#!/usr/bin/env python3
"""
GAT 多因子 Alpha 策略 - 训练脚本
基于图注意力网络的多因子股票Alpha策略

作者：王成龙 (Chenglong Wang)
创建时间：2026-03-05
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

class GATMultiFactorModel(nn.Module):
    """GAT多因子模型"""
    
    def __init__(self, num_features, hidden_channels=64, heads=4, dropout=0.2):
        super(GATMultiFactorModel, self).__init__()
        
        # GAT层
        self.gat1 = GATConv(num_features, hidden_channels, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, dropout=dropout)
        
        # 全连接层
        self.fc1 = nn.Linear(hidden_channels, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index):
        # GAT层
        x = F.elu(self.gat1(x, edge_index))
        x = self.dropout(x)
        x = F.elu(self.gat2(x, edge_index))
        
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x

class FactorDataGenerator:
    """因子数据生成器"""
    
    def __init__(self, num_stocks=100, num_factors=20, time_periods=1000):
        self.num_stocks = num_stocks
        self.num_factors = num_factors
        self.time_periods = time_periods
        
    def generate_factors(self):
        """生成多因子数据"""
        print("生成多因子数据...")
        
        # 生成股票代码
        stock_codes = [f'STK{i:03d}' for i in range(self.num_stocks)]
        
        # 生成因子名称
        factor_names = [
            '市值因子', '估值因子', '动量因子', '波动率因子', '流动性因子',
            '质量因子', '成长因子', '价值因子', '技术因子', '情绪因子',
            '风险因子', '行业因子', '宏观因子', '市场因子', '规模因子',
            '反转因子', '盈利因子', '杠杆因子', '分红因子', '贝塔因子'
        ]
        
        # 生成时间序列
        dates = pd.date_range(start='2023-01-01', periods=self.time_periods, freq='D')
        
        # 生成因子数据
        factor_data = {}
        for factor in factor_names:
            # 每个因子有随机的基础值和相关性
            base_value = np.random.randn(self.time_periods, 1)
            stock_specific = np.random.randn(self.time_periods, self.num_stocks) * 0.3
            factor_data[factor] = base_value + stock_specific
        
        # 生成收益率数据
        # 假设收益率与因子线性相关，加上随机噪声
        returns = np.zeros((self.time_periods, self.num_stocks))
        factor_weights = np.random.randn(self.num_factors, self.num_stocks) * 0.1
        
        for i, factor in enumerate(factor_names[:self.num_factors]):
            returns += factor_weights[i] * factor_data[factor]
        
        # 添加市场噪声
        market_noise = np.random.randn(self.time_periods, 1) * 0.5
        returns += market_noise
        
        # 添加特质噪声
        idiosyncratic_noise = np.random.randn(self.time_periods, self.num_stocks) * 0.2
        returns += idiosyncratic_noise
        
        return {
            'stock_codes': stock_codes,
            'factor_names': factor_names,
            'dates': dates,
            'factor_data': factor_data,
            'returns': returns,
            'factor_weights': factor_weights
        }
    
    def create_graph_structure(self, stock_codes, factor_correlation_threshold=0.3):
        """创建股票图结构（基于因子相关性）"""
        print("创建图结构...")
        
        num_stocks = len(stock_codes)
        
        # 生成随机关联矩阵（模拟因子相关性）
        correlation_matrix = np.random.randn(num_stocks, num_stocks)
        correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2  # 对称化
        np.fill_diagonal(correlation_matrix, 1)  # 对角线为1
        
        # 创建边列表
        edges = []
        edge_weights = []
        
        for i in range(num_stocks):
            for j in range(i + 1, num_stocks):
                if abs(correlation_matrix[i, j]) > factor_correlation_threshold:
                    edges.append([i, j])
                    edge_weights.append(correlation_matrix[i, j])
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_weights = torch.tensor(edge_weights, dtype=torch.float)
        
        return edge_index, edge_weights, correlation_matrix

class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, initial_capital=1000000, transaction_cost=0.001):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.portfolio_value = [initial_capital]
        self.positions = []
        self.trades = []
        
    def run_backtest(self, signals, returns, dates):
        """运行回测"""
        print("运行回测...")
        
        capital = self.initial_capital
        position = np.zeros(len(signals[0]))
        
        for t in range(1, len(signals)):
            # 生成交易信号（简单版本：做多前10%的股票）
            signal_t = signals[t]
            num_long = max(1, int(len(signal_t) * 0.1))
            long_indices = np.argsort(signal_t)[-num_long:]
            
            # 计算目标仓位（等权重）
            target_position = np.zeros_like(position)
            target_position[long_indices] = 1.0 / num_long
            
            # 计算交易成本
            turnover = np.sum(np.abs(target_position - position))
            transaction_cost = turnover * capital * self.transaction_cost
            
            # 更新仓位
            position = target_position
            
            # 计算当日收益
            daily_return = np.sum(position * returns[t])
            capital = capital * (1 + daily_return) - transaction_cost
            
            # 记录
            self.portfolio_value.append(capital)
            self.positions.append(position.copy())
            
            if turnover > 0:
                self.trades.append({
                    'date': dates[t],
                    'turnover': turnover,
                    'cost': transaction_cost
                })
        
        return self.calculate_metrics()
    
    def calculate_metrics(self):
        """计算绩效指标"""
        portfolio_values = np.array(self.portfolio_value)
        returns = portfolio_values[1:] / portfolio_values[:-1] - 1
        
        # 年化收益率
        annual_return = np.mean(returns) * 252
        
        # 年化波动率
        annual_volatility = np.std(returns) * np.sqrt(252)
        
        # 夏普比率
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (peak - portfolio_values) / peak
        max_drawdown = np.max(drawdown)
        
        # 索提诺比率（只考虑下行风险）
        downside_returns = returns[returns < 0]
        downside_std = np.std(downside_returns) * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = annual_return / downside_std if downside_std > 0 else 0
        
        return {
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'sortino_ratio': sortino_ratio,
            'final_value': portfolio_values[-1],
            'total_return': (portfolio_values[-1] / self.initial_capital - 1)
        }

def main():
    """主函数"""
    print("=" * 60)
    print("GAT 多因子 Alpha 策略 - 训练脚本")
    print("=" * 60)
    
    # 1. 生成数据
    print("\n1. 数据准备...")
    data_gen = FactorDataGenerator(num_stocks=100, num_factors=20, time_periods=500)
    data = data_gen.generate_factors()
    
    # 2. 创建图结构
    edge_index, edge_weights, corr_matrix = data_gen.create_graph_structure(
        data['stock_codes'], factor_correlation_threshold=0.2
    )
    
    # 3. 准备训练数据
    print("\n2. 准备训练数据...")
    
    # 将因子数据转换为特征矩阵
    num_stocks = len(data['stock_codes'])
    num_time_periods = len(data['dates'])
    num_factors = len(data['factor_names'])
    
    # 创建特征矩阵 [num_stocks, num_factors]
    features = np.zeros((num_stocks, num_factors))
    for i, factor in enumerate(data['factor_names']):
        features[:, i] = data['factor_data'][factor][-1, :]  # 使用最新一期数据
    
    # 标准化特征
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # 转换为PyTorch张量
    x = torch.tensor(features_scaled, dtype=torch.float)
    
    # 4. 训练GAT模型
    print("\n3. 训练GAT模型...")
    
    model = GATMultiFactorModel(
        num_features=num_factors,
        hidden_channels=64,
        heads=4,
        dropout=0.2
    )
    
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    criterion = nn.MSELoss()
    
    # 生成训练目标（未来收益率）
    target_returns = data['returns'][-1, :].reshape(-1, 1)
    y = torch.tensor(target_returns, dtype=torch.float)
    
    # 训练循环
    num_epochs = 100
    train_losses = []
    
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(x, edge_index)
        
        # 计算损失
        loss = criterion(outputs, y)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}")
    
    # 5. 生成预测信号
    print("\n4. 生成预测信号...")
    model.eval()
    with torch.no_grad():
        predictions = model(x, edge_index).numpy().flatten()
    
    # 6. 回测
    print("\n5. 运行回测...")
    backtester = BacktestEngine(initial_capital=1000000, transaction_cost=0.001)
    
    # 生成历史信号（简化：使用模型预测作为信号）
    historical_signals = []
    for t in range(num_time_periods - 100, num_time_periods):
        # 使用当前时刻的因子数据生成信号
        current_features = np.zeros((num_stocks, num_factors))
        for i, factor in enumerate(data['factor_names']):
            current_features[:, i] = data['factor_data'][factor][t, :]
        
        current_features_scaled = scaler.transform(current_features)
        x_current = torch.tensor(current_features_scaled, dtype=torch.float)
        
        with torch.no_grad():
            signal = model(x_current, edge_index).numpy().flatten()
            historical_signals.append(signal)
    
    historical_signals = np.array(historical_signals)
    test_returns = data['returns'][-100:, :]
    test_dates = data['dates'][-100:]
    
    metrics = backtester.run_backtest(historical_signals, test_returns, test_dates)
    
    # 7. 输出结果
    print("\n6. 绩效指标:")
    print("-" * 40)
    print(f"年化收益率: {metrics['annual_return']:.2%}")
    print(f"年化波动率: {metrics['annual_volatility']:.2%}")
    print(f"夏普比率: {metrics['sharpe_ratio']:.2f}")
    print(f"索提诺比率: {metrics['sortino_ratio']:.2f}")
    print(f"最大回撤: {metrics['max_drawdown']:.2%}")
    print(f"最终净值: ¥{metrics['final_value']:,.2f}")
    print(f"总收益率: {metrics['total_return']:.2%}")
    
    # 8. 可视化
    print("\n7. 生成可视化图表...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 净值曲线
    axes[0, 0].plot(backtester.portfolio_value)
    axes[0, 0].set_title('投资组合净值曲线')
    axes[0, 0].set_xlabel('交易日')
    axes[0, 0].set_ylabel('净值 (¥)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 收益率分布
    portfolio_values = np.array(backtester.portfolio_value)
    returns = portfolio_values[1:] / portfolio_values[:-1] - 1
    axes[0, 1].hist(returns, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].set_title('日收益率分布')
    axes[0, 1].set_xlabel('日收益率')
    axes[0, 1].set_ylabel('频数')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 训练损失
    axes[1, 0].plot(train_losses)
    axes[1, 0].set_title('训练损失曲线')
    axes[1, 0].set_xlabel('训练轮次')
    axes[1, 0].set_ylabel('损失值')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 预测信号分布
    axes[1, 1].hist(predictions, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 1].set_title('预测信号分布')
    axes[1, 1].set_xlabel('预测信号')
    axes[1, 1].set_ylabel('频数')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = "/Users/jackiewang/.openclaw/workspace/quant_projects/01_gat_multi_factor_alpha"
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(f"{output_dir}/gat_analysis.png", dpi=150, bbox_inches='tight')
    print(f"图表已保存至: {output_dir}/gat_analysis.png")
    
    # 保存模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'edge_index': edge_index,
        'factor_names': data['factor_names']
    }, f"{output_dir}/gat_model.pth")
    
    print(f"模型已保存至: {output_dir}/gat_model.pth")
    
    # 保存回测结果
    results_df = pd.DataFrame({
        'portfolio_value': backtester.portfolio_value,
        'date': list(data['dates'][-100:]) + [data['dates'][-1]]  # 对齐日期
    })
    results_df.to_csv(f"{output_dir}/backtest_results.csv", index=False)
    
    print(f"回测结果已保存至: {output_dir}/backtest_results.csv")
    
    print("\n" + "=" * 60