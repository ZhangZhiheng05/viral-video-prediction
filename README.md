# YouTube 爆款潜力预测系统

基于视频发布前元数据（标题、标签、分类、发布时间、UP主信息等）预测视频是否具有爆款潜力的机器学习系统。

## 核心设计原则

**严格避免数据泄露**：仅使用视频发布时即可获得的信息
- 特征来源：标题文本、标签、发布时间、视频分类、UP主信息
- 彻底排除：播放量、点赞、评论、分享等发布后互动数据
- 标签定义：YouTube按国家内播放量前20%定义爆款潜力

## 项目结构

```text
.
├── youtube/                     # YouTube 原始CSV数据（需自行下载）
├── project/
│   ├── main.py                  # 主流程入口（一键运行全流程）
│   ├── app.py                   # Web预测服务（HTML预测页面）
│   ├── business_predictor.py    # 单条/批量业务预测接口
│   ├── input_samples.csv        # 批量预测样本输入
│   ├── requirements.txt         # Python 依赖
│   ├── templates/
│   │   └── index.html           # 爆款预测网页
│   ├── preprocessing/           # 数据加载与清洗
│   ├── feature_engineering/     # 发布前特征工程
│   ├── models/                  # 模型训练与评估
│   ├── visualization/           # 可视化图表生成
│   └── output/
│       ├── best_model.pkl
│       ├── features_labeled.csv
│       ├── analysis_report.txt
│       └── figures/
└── README.md
```

## 快速开始

```bash
cd project
pip install -r requirements.txt
```

### HTML网页预测
```bash
python app.py
# 浏览器打开 http://localhost:5000
```

网页输入字段包括标题、描述、标签、分类、国家、发布时间、频道名称和频道历史热视频数。频道历史热视频数普通用户不知道时填 `1` 即可；不要直接把粉丝量加进当前模型，除非重新训练包含粉丝量的数据集。

### 命令行预测
```bash
python business_predictor.py --demo
python business_predictor.py --input input_samples.csv --output output/business_predictions.csv
```

### 完整训练流程
```bash
python main.py
```

## 特征说明

模型使用的特征全部为发布前可获取信息：
- **文本特征**：标题长度、描述长度、标签数量、符号统计等
- **情感特征**：积极词、消极词、情感极性等
- **时间特征**：发布小时、星期、黄金时段、深夜、周末等
- **类别和国家特征**：视频分类编码、国家编码和主要国家独热特征
- **UP主特征**：历史热门频次、名称长度、头部UP主标记
- **UP主特征泄露修正**：仅基于训练集统计UP主影响力，映射至测试集

## 模型效果

在YouTube测试集上训练多个模型：
- Logistic Regression
- Random Forest
- XGBoost

最佳模型ROC-AUC约0.83，证明仅凭发布前元数据即可有效预测爆款潜力。

## 数据说明

GitHub仓库未放入体积较大的YouTube原始CSV。如需完整复现实验，可下载Kaggle数据集 **Trending YouTube Video Statistics**，将各国家CSV与分类JSON文件放入 `youtube/` 文件夹中。

## 技术栈

- Python
- pandas / numpy
- scikit-learn
- XGBoost
- Flask
- matplotlib / seaborn / wordcloud
- jieba