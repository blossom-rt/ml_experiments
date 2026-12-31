# ML Experiments

机器学习与深度学习课程实验仓库，包含两个独立实验：基于 5 种传统分类器的油气管道腐蚀缺陷预测（`part1/`），以及基于改进 CNN 的 MNIST 手写数字识别与交互式 [Flask Web 演示](part2/webapp/README.md)（`part2/`）。

## 安装依赖

```bash
pip install -r requirements.txt
```

如需 GPU 训练（实验二），请从 [pytorch.org](https://pytorch.org) 安装对应 CUDA 版本的 PyTorch。

> 所有脚本均会切换工作目录到自身所在位置，从任意路径运行均可。
> MNIST 数据集在首次运行 `cnn_training.py` 时自动下载；若受网络限制，可手动从 [Google Cloud Storage](https://storage.googleapis.com/cvdf-datasets/mnist/) 下载 4 个 IDX gzip 文件并解压至 `part2/data/MNIST/raw/`。

## 实验一：管道腐蚀缺陷预测（`part1/`）

在 10,292 条样本、8 个油井生产特征（井口温度、井口压力、气/油/水产率、BSW 含水率、CO₂ 摩尔分数、气体比重）上对腐蚀速率 `CR > 0.211` 执行二分类，系统对比 5 种 scikit-learn 分类器调参前后的表现。

**流程**：
1. 数据加载 → 标签二值化（阈值 0.211）→ 70/30 分层划分（7,204 训练 / 3,088 测试）→ 仅在训练集拟合 `MinMaxScaler`
2. 默认参数训练与评估 5 个分类器（SVM、随机森林、KNN、梯度提升、决策树）
3. 对每个模型使用 `Pipeline([('scaler', MinMaxScaler()), ('clf', ...)])` 执行 5 折交叉验证 `GridSearchCV` 网格搜索（每折独立拟合缩放器，消除折间统计量泄漏）
4. 使用最优参数在训练集重训并评估 Accuracy、Precision、Recall、F1 与 ROC-AUC
5. 自动导出 12 张以上对比图表（准确率对比、混淆矩阵、ROC/PR 曲线、雷达图与特征重要性）

| 模型 | 调参前准确率 | 调参后准确率 | 加权 F1 | ROC-AUC |
| --- | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | 95.82% | **97.47%** | **0.9747** | **0.9881** |
| **Gradient Boosting** | 87.76% | 92.68% | 0.9268 | 0.9761 |
| **Random Forest** | 90.22% | 90.45% | 0.9045 | 0.9697 |
| **KNN** | 85.85% | 90.28% | 0.9027 | 0.9646 |
| **Decision Tree** | 82.35% | 83.19% | 0.8320 | 0.8475 |

**数据来源与关联说明**：
- 数据集 `part1/generated_dataset.csv` 源自 [Abimbola-ai/Oil-and-gas-pipeline-leakage](https://github.com/Abimbola-ai/Oil-and-gas-pipeline-leakage)（上游未附带开源许可协议），主体为随机生成（`seed=42`）并经回归模型预测补全 `CR-corrosion defect` 目标的合成数据，并非纯现场实测数据，仅用于课程实验与复现交流。
- 参考论文：Aljameel, S. S., Alomari, D. M., Alismail, S., Khawaher, F., Alkhudhair, A. A., Aljubran, F., & Alzannan, R. M. (2022). *An Anomaly Detection Model for Oil and Gas Pipelines Using Machine Learning*. Computation, 10(8), 138. https://doi.org/10.3390/computation10080138
- 仓库关联：`part1/` 传统机器学习基线与独立仓库 [oil-gas-pipeline-corrosion-detection-ml](https://github.com/blossom-rt/oil-gas-pipeline-corrosion-detection-ml) 的阶段一共享同一份合成数据与实验流程（后者进一步延伸对比了 Deep MLP 与 TabNet）。相比原论文第 3.2.2–3.3 节在划分前全量归一化，当前代码已改进为划分后仅在训练集拟合 `MinMaxScaler`。

![实验一模型调参前后准确率对比](part1/results/accuracy_comparison.png)
*5 种传统分类器在管道腐蚀二分类任务上经 Pipeline 折内缩放 + 5 折 GridSearchCV 调参前后的准确率对比。*

**运行**：
```bash
cd part1
python traditional_machine_learning_models.py
```

## 实验二：MNIST 手写数字识别（`part2/`）

在 MNIST（60,000 训练 / 10,000 测试）上训练改进卷积神经网络 `ImprovedCNN`，并提供命令行推理与浏览器端实时手写识别演示。

### 模型结构

```
ImprovedCNN（871,530 参数）
├─ 卷积块 1：Conv(1→32) → BN → ReLU → Conv(32→32) → BN → ReLU → MaxPool → Dropout(0.25)
├─ 卷积块 2：Conv(32→64) → BN → ReLU → Conv(64→64) → BN → ReLU → MaxPool → Dropout(0.25)
└─ 分类器：   FC(3136→256) → BN → ReLU → Dropout(0.5) → FC(256→10)
```

### 训练配置与实测结果

- 数据划分与可复现性：从官方 60,000 训练样本中固定随机种子（`SEED=42`，启用 cuDNN 确定性模式）划分 **54,000 训练 / 6,000 验证**；官方 10,000 测试样本全程隔离，仅在模型选择完成后单次盲测
- 数据增强：随机旋转（±10°）+ 随机仿射平移（±10%），验证集与测试集不做增强
- 优化与调度：Adam（`lr=0.001`）+ `ReduceLROnPlateau(factor=0.5, patience=2)`（仅依据验证集损失），Batch Size 64，共 10 轮
- 过程记录：TensorBoard 日志保存在 `part2/runs/mnist_cnn_improved/`，指标汇总保存在 `part2/docs/training_summary.json`，最佳权重（基于验证集选出 Epoch 9：验证准确率 **99.42%** / 5,965 of 6,000，验证损失 **0.0202**）保存为 `part2/best_mnist_cnn.pth`
- **官方测试集单次盲测结果**：**99.41% 准确率（9,941 / 10,000）**，测试集交叉熵损失 **0.0160**（10 轮内验证损失持续改善，未触发学习率衰减）

![ImprovedCNN 在 MNIST 上的训练曲线](part2/docs/training_curves.png)
*10 轮训练/验证交叉熵损失（左）与验证集准确率曲线（右），红点为基于验证集选出的 Epoch 9 权重（99.42%），绿色虚线为官方 10,000 测试集单次盲测结果（99.41%，Loss 0.0160）。*

**运行**：
```bash
cd part2
python cnn_training.py
```

### 命令行推理

对任意手写数字图片进行预测：

```bash
cd part2
python predict_digit.py path/to/your_digit.png
```

脚本自动完成灰度转换、28×28 缩放、白底黑字自动反色与 MNIST 均值/方差标准化（`mean=0.1307, std=0.3081`），输出预测数字与概率柱状图。

### Web 演示（`part2/webapp/`）

在浏览器中直接体验模型推理：支持上传 / 拖入 / `Ctrl+V` 粘贴图片、手写画板（抬笔 260 ms 自动识别）以及随机抽取 MNIST 测试样本，右侧实时显示识别结果、置信度、模型实际看到的 28×28 输入以及 10 类概率分布。

![手写数字识别 Web 演示界面](part2/webapp/docs/preview.png)

**运行**（需先生成 `part2/best_mnist_cnn.pth`）：

```bash
cd part2/webapp
python app.py
```

打开 <http://127.0.0.1:5000> 即可访问。

- 接口：`GET /api/health`、`POST /api/predict`、`GET /api/example`
- 预处理沿用 MNIST 原始规范：裁切笔画包围盒 → 等比缩放到 20×20 → 按质心居中到 28×28 并自动反色，提升画板与拍照输入的识别稳定性

详细实现与接口说明见 [part2/webapp/README.md](part2/webapp/README.md)。

### 数据加载与单元测试

- `part2/load_mnist.py`：解析原始 MNIST IDX 二进制文件（优先 `idx2numpy`，缺失时自动回退至标准库 `struct`），支持样本与标签分布可视化
- `tests/test_part1.py` 与 `tests/test_part2.py`：覆盖数据预处理、评估指标与模型前向结构的单元测试
