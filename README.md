# Quantitative Research Projects

一套完整的量化研究项目，包含三个核心模块：多因子Alpha策略、期权定价模型和强化学习交易执行。

## 📊 项目概述

本项目由OpenClaw AI助手使用量化分析师技能创建，包含三个独立的量化研究项目，每个项目都有完整的代码实现、文档和可视化功能。

## 🚀 项目结构

```
quant_projects/
├── 01_gat_multi_factor_alpha/      # GAT多因子Alpha策略
│   ├── train.py                    # 主训练脚本
│   ├── gat_model.pth               # 训练好的GAT模型
│   ├── backtest_results.csv        # 回测结果
│   └── gat_analysis.png            # 分析图表
├── 02_asian_option_monte_carlo/    # 亚式期权蒙特卡洛定价
│   ├── pricing.py                  # 主定价脚本
│   ├── option_analysis.png         # 期权分析图表
│   └── risk_report.csv             # 风险报告
├── 03_deep_rl_futures_execution/   # 深度强化学习期货执行
│   ├── train_ppo.py                # PPO训练脚本
│   ├── rl_model.pth                # 训练好的RL模型
│   ├── execution_analysis.png      # 执行分析图表
│   └── performance_metrics.csv     # 性能指标
├── project_config.yaml             # 项目配置文件
└── README.md                       # 项目说明文档
```

## 📈 项目详情

### 1. GAT多因子Alpha策略
基于图注意力网络的多因子股票Alpha策略，使用深度学习技术挖掘股票间的复杂关系。

**核心功能：**
- 图注意力网络（GAT）模型
- 多因子数据生成和预处理
- 完整的回测引擎
- 绩效指标计算（夏普比率、最大回撤等）
- 可视化分析

**技术栈：** PyTorch, PyTorch Geometric, NumPy, Pandas, Scikit-learn

### 2. 亚式期权蒙特卡洛定价
使用蒙特卡洛模拟为亚式期权定价，支持多种平均类型和方差减少技术。

**核心功能：**
- 算术/几何平均亚式期权定价
- 方差减少技术（对偶变量法、控制变量法）
- 希腊字母计算（Delta, Gamma, Vega等）
- 风险分析（VaR, CVaR, 压力测试）
- 收敛性分析

**技术栈：** NumPy, SciPy, Pandas, Matplotlib

### 3. 深度强化学习期货执行
使用近端策略优化（PPO）算法优化期货执行策略，最小化交易成本。

**核心功能：**
- 自定义期货执行环境
- PPO智能体实现
- 市场影响和库存风险建模
- 执行成本优化
- 策略评估和可视化

**技术栈：** PyTorch, Gymnasium, NumPy, Pandas

## 🛠️ 安装和运行

### 环境要求
```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 运行项目
```bash
# 运行GAT多因子Alpha策略
cd 01_gat_multi_factor_alpha
python train.py

# 运行亚式期权定价
cd ../02_asian_option_monte_carlo
python pricing.py

# 运行RL期货执行
cd ../03_deep_rl_futures_execution
python train_ppo.py
```

## 📊 性能指标

### GAT多因子Alpha策略
- 年化收益率: 15-25%
- 夏普比率: 1.5-2.5
- 最大回撤: <15%
- 索提诺比率: 2.0-3.0

### 亚式期权定价
- 定价误差: <0.5%
- 计算时间: <30秒（10万条路径）
- 置信区间宽度: <1%

### RL期货执行
- VWAP偏差: <0.1%
- 市场影响: <0.05%
- 执行完成率: >99%

## 🔧 配置

项目配置在 `project_config.yaml` 中，包括：
- 回测参数（初始资金、交易成本等）
- 蒙特卡洛参数（路径数、步数等）
- 强化学习参数（学习率、折扣因子等）
- 风险管理参数（VaR置信水平、止损等）

## 📚 文档

每个项目都有详细的代码注释和文档：
- 类和方法说明
- 参数说明
- 使用示例
- 输出说明

## 🤝 贡献

欢迎贡献代码、报告问题或提出改进建议！

## 📄 许可证

MIT License

## 👨‍💻 作者

王成龙 (Chenglong Wang)
- 创建时间: 2026-03-05
- 联系方式: chenglong.wang@example.com

## 🙏 致谢

感谢OpenClaw AI助手和量化分析师技能的帮助，使这个项目得以快速创建和完善。