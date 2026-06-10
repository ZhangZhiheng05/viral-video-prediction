# YouTube 爆款预测 - 项目文档

## 功能模块

| 模块 | 文件 | 功能 |
|------|------|------|
| 数据预处理 | `preprocessing/` | YouTube CSV加载、去重、清洗、日期解析 |
| 特征工程 | `feature_engineering/` | 发布前元数据特征提取（文本、情感、时间、分类、UP主） |
| 模型训练 | `models/train.py` | Logistic Regression / Random Forest / XGBoost训练与评估 |
| 可视化 | `visualization/plots.py` | 数据分析图、ROC曲线、混淆矩阵、特征重要性 |
| 业务预测 | `business_predictor.py` | 单条/批量视频爆款概率预测 |
| Web预测 | `app.py` | Flask Web服务 + HTML预测页面 |

## 使用方式

### 1. HTML 网页预测（推荐）

```bash
python app.py
# 浏览器访问 http://localhost:5000
# 输入标题、描述、标签等信息 → 即时预测爆款概率
```

网页输入字段包括标题、描述、标签、分类、国家、发布时间、频道名称和频道历史热视频数。频道历史热视频数用于近似创作者历史表现，普通用户不知道时填 `1` 即可；不建议直接加入粉丝量，除非重新训练包含粉丝量的数据集和模型。

### 2. 命令行预测

```bash
# 演示单条预测
python business_predictor.py --demo

# 批量预测
python business_predictor.py --input input_samples.csv --output output/predictions.csv
```

### 3. 完整训练流程

```bash
python main.py
# 依次执行: 数据预处理 → 特征工程 → 模型训练 → 可视化 → 报告生成
```

## 核心设计

### 严格无数据泄露
所有特征均为视频发布时即可获得的信息。不使用播放量、点赞、评论等发布后数据。

### UP主特征泄露修正
频道影响力(author_influence)、视频数(author_video_count)、头部标记(author_is_top) 仅基于训练集统计，映射至测试集，避免信息泄露。

### 爆款定义
YouTube多国家数据按国家内播放量前20%定义爆款潜力标签。

## 输出文件

| 文件 | 说明 |
|------|------|
| `output/youtube_processed.csv` | 预处理后的YouTube数据 |
| `output/features_labeled.csv` | 特征矩阵（含标签） |
| `output/best_model.pkl` | 训练好的最佳模型 |
| `output/analysis_report.txt` | 自动生成的分析报告 |
| `output/figures/` | 所有可视化图表 |

## 依赖

见 `requirements.txt`