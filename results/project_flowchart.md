# 本地匹配模型深度学习训练流程

```mermaid
flowchart TB
    A[data/training_samples.json + data/train.json] --> B[train.py 特征提取]
    B --> C[特征拼接: 16个规则特征 + 40个TF-IDF特征 = 56维]
    C --> D[ResumeMatchRegressor MLP神经网络]
    D --> E[MSE损失函数 回归训练 200轮 早停]
    E --> F[models/best_model.pth 神经网络权重]
    E --> G[models/tfidf.pkl TF-IDF参数]
    E --> H[results/ 训练曲线与报告]
    F --> I[local_matcher.py 在线推理引擎]
    G --> I
    I --> J[engine.py 调用 → app.py 主页面展示]
```

## 流程说明

1. 训练数据从 `data/` 目录的两个JSON文件读取
2. `train.py` 对每条数据进行特征提取：TF-IDF向量(40维) + 规则特征(16维) = 56维输入
3. 56维向量输入 MLP 神经网络(128个隐藏层神经元)，输出一个匹配分数
4. 用MSE损失函数计算预测分数和真实分数的差距，反向传播更新网络参数
5. 训练200轮，每轮记录各项指标；如果验证集MAE连续30轮不下降就提前停止
6. 训练完成后保存两个文件到 `models/`：神经网络权重(.pth)和TF-IDF参数(.pkl)
7. `local_matcher.py` 加载这两个文件，在网页应用中进行在线推理