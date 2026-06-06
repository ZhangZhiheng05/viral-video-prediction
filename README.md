# Viral Video Prediction System

基于视频发布前元数据的爆款潜力预测系统。项目目标是在视频刚发布、还没有播放量和互动数据时，仅用标题、标签、发布时间、分类、国家和创作者历史表现等可提前获得的信息，预测视频成为爆款的概率。

## 项目亮点

- **严格避免数据泄露**：训练特征不使用播放量、点赞数、评论数、收藏数、弹幕数等发布后指标。
- **跨平台验证**：使用 YouTube 历史数据训练模型，并用 B 站热搜数据验证热度规律的迁移能力。
- **可解释特征工程**：构建 60 维手工特征，覆盖文本、情感、语言、发布时间、分类、国家和创作者影响力。
- **可直接演示的业务预测接口**：支持单条视频预测和 CSV 批量预测，输出爆款概率、潜力等级和运营建议。

## 核心结果

| 模型 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6063 | 0.2717 | 0.5764 | 0.3693 | 0.6347 |
| Random Forest | 0.8193 | 0.5442 | 0.5942 | 0.5681 | 0.8281 |
| XGBoost | 0.7818 | 0.4688 | 0.6836 | 0.5562 | **0.8299** |

跨平台验证中，将 YouTube 训练得到的模型迁移到 B 站热搜数据，ROC-AUC 为 0.5298。由于 B 站样本本身已经来自热门榜，迁移难度更高，但结果仍高于随机基线，说明模型捕捉到了一部分跨平台通用的热度规律。

## 项目结构

```text
.
├── bilibili/                    # B 站热搜样例数据
├── project/
│   ├── main.py                  # 完整训练、评估和图表生成入口
│   ├── business_predictor.py    # 业务级预测接口
│   ├── predict_demo.py          # 演示脚本
│   ├── input_samples.csv        # 批量预测样例输入
│   ├── requirements.txt         # Python 依赖
│   ├── preprocessing/           # 数据预处理
│   ├── feature_engineering/     # 特征工程
│   ├── models/                  # 模型训练与时间切分验证
│   ├── visualization/           # 可视化图表生成
│   └── output/
│       ├── best_model.pkl       # 已训练模型
│       ├── features_labeled.csv # 预测演示所需特征列参考
│       ├── analysis_report.txt  # 实验分析报告
│       └── figures/             # 核心可视化结果
└── README.md
```

## 快速开始

```bash
cd project
pip install -r requirements.txt
python business_predictor.py --demo
```

批量预测：

```bash
python business_predictor.py --input input_samples.csv --output output/business_predictions.csv
```

输出字段包括：

- `viral_probability`：成为爆款的预测概率
- `prediction`：二分类预测结果
- `risk_level`：高潜力 / 中等潜力 / 低潜力
- `business_suggestion`：面向内容运营的发布建议

## 重新训练模型

完整训练流程：

```bash
cd project
python main.py
```

`main.py` 会依次执行数据预处理、特征工程、模型训练、跨平台验证、图表生成和分析报告生成。

由于 YouTube 原始 CSV 数据体积较大，未放入 GitHub 仓库。若需要完整复现实验，请下载 Kaggle 数据集 **Trending YouTube Video Statistics**，并将各国家 CSV 与分类 JSON 文件放到仓库根目录的 `youtube/` 文件夹中。B 站热搜样例数据已保留在 `bilibili/`。

## 方法说明

标签定义：

- YouTube：按国家内播放量前 20% 定义为爆款潜力视频。
- B 站：按热搜样本内部热度前 20% 构造弱标签，用于跨平台验证。

特征设计：

- 文本特征：标题长度、描述长度、标签数量、符号统计、多语言词元等。
- 情感特征：积极词、消极词、情感极性等。
- 时间特征：发布小时、星期、黄金时段、深夜、周末等。
- 类别和国家特征：视频分类编码、国家编码和主要国家 one-hot 特征。
- 创作者特征：历史上榜次数、创作者名称长度、头部创作者标记等。

## 技术栈

- Python
- pandas / numpy
- scikit-learn
- XGBoost
- matplotlib / seaborn / wordcloud
- jieba

## 适用场景

这个项目适合作为内容平台、短视频运营、推荐系统冷启动和数据分析建模方向的作品展示。它重点体现了数据清洗、特征工程、模型对比、数据泄露控制、跨平台验证和业务化预测接口设计。
