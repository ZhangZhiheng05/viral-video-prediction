# Viral Video Prediction System

一个面向内容平台冷启动场景的爆款视频预测项目。项目用发布前可获得的元数据训练 YouTube 爆款预测模型，并补充 B 站时间序列验证，展示从数据清洗、特征工程、模型训练、偏差诊断到业务化预测接口的完整流程。

## 项目亮点

- **冷启动预测**：在视频刚发布时，仅使用标题、标签、发布时间、分类、国家和创作者历史表现等发布前信息预测爆款概率。
- **避免数据泄露**：发布前模型不使用播放量、点赞数、评论数、收藏数、弹幕数等发布后互动指标。
- **多模型对比**：对比 Logistic Regression、Random Forest 和 XGBoost，最终 XGBoost 在 YouTube 验证集上 ROC-AUC 达到 **0.8299**。
- **验证集偏差诊断**：识别 B 站热搜样本缺少真实非爆款的问题，并新增 B 站 10,000 视频时间序列数据作为补充验证。
- **业务化输出**：提供单条和批量预测接口，输出爆款概率、潜力等级和运营建议。

## 核心结果

### YouTube 发布前元数据预测

| 模型 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6063 | 0.2717 | 0.5764 | 0.3693 | 0.6347 |
| Random Forest | 0.8193 | 0.5442 | 0.5942 | 0.5681 | 0.8281 |
| XGBoost | 0.7818 | 0.4688 | 0.6836 | 0.5562 | **0.8299** |

### B 站验证补充

早期版本将 YouTube 模型迁移到 B 站热搜样本，ROC-AUC 约为 `0.5298`。进一步分析后发现，热搜数据几乎全是热门视频，缺少严格意义上的非爆款负样本，因此不适合作为强 AUC 泛化证据。

新增 B 站 10,000 视频时间序列数据验证改为非泄露方案：只使用发布后 1 小时内的增长率、互动比例和速度变化，不再使用 `views_at_window`、`log_views`、`views_per_hour` 等播放绝对规模特征。该任务使用这些趋势形状特征预测最终播放量是否进入样本前 20%。这不是纯冷启动预测，但能提供真实低播放样本，并展示模型在 B 站原生数据上的早期排序能力。

| 切分 | 最佳模型 | ROC-AUC | PR-AUC | Precision@Top10% |
| --- | --- | ---: | ---: | ---: |
| 随机分层切分 | XGBoost | 0.8329 | 0.5889 | 0.7000 |
| 时间切分 | XGBoost | 0.8151 | 0.5287 | 0.5900 |

需要注意的是，该 B 站时间序列数据的首次观测播放量已经接近最终播放量，首次观测播放量 / 最终播放量中位数约为 `99.75%`。因此当前实验主动移除了播放量绝对值，只保留增长率、互动比例和速度变化等趋势形状特征；时间切分 ROC-AUC 从虚高的 `1.0000` 回落到更可信的 `0.8151`。

## 项目结构

```text
.
├── bilibili/                    # B 站热搜样例数据
├── data/
│   └── bilibili_timeseries/     # B 站时间序列验证数据
├── project/
│   ├── main.py                  # 主流程入口
│   ├── business_predictor.py    # 单条/批量业务预测接口
│   ├── input_samples.csv        # 批量预测样例输入
│   ├── requirements.txt         # Python 依赖
│   ├── preprocessing/           # 数据加载与清洗
│   ├── feature_engineering/     # 发布前特征与时间序列特征
│   ├── models/                  # 模型训练、时间切分验证、B站时序验证
│   ├── visualization/           # 可视化图表生成
│   └── output/
│       ├── best_model.pkl
│       ├── features_labeled.csv
│       ├── analysis_report.txt
│       ├── bilibili_timeseries_validation.txt
│       ├── bilibili_timeseries_model_comparison.csv
│       └── figures/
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

B 站时间序列验证：

```bash
python models/bilibili_timeseries_validation.py
```

完整训练流程：

```bash
python main.py
```

## 方法说明

发布前模型的标签定义：YouTube 数据按国家内播放量前 20% 定义为爆款潜力视频。

发布前模型使用的特征包括：

- 文本特征：标题长度、描述长度、标签数量、符号统计、多语言词元等。
- 情感特征：积极词、消极词、情感极性等。
- 时间特征：发布小时、星期、黄金时段、深夜、周末等。
- 类别和国家特征：视频分类编码、国家编码和主要国家 one-hot 特征。
- 创作者特征：历史上榜次数、创作者名称长度、头部创作者标记等。

B 站时间序列验证使用的特征包括：1 小时窗口内的播放增长率、弹幕增长率、评论增长率、速度变化、互动比例、观测密度和首次观测时间；不使用播放量绝对值。

## 数据说明

GitHub 仓库没有放入体积较大的 YouTube 原始 CSV 和部分中间产物。若需要完整复现实验，可下载 Kaggle 数据集 **Trending YouTube Video Statistics**，并将各国家 CSV 与分类 JSON 文件放到仓库根目录的 `youtube/` 文件夹中。

B 站时间序列验证依赖 `data/bilibili_timeseries/BilibiliVideoData_10000.json`。仓库保留该数据文件、验证脚本和核心结果文件；如果只想快速查看业务预测演示，也可以直接运行已训练模型。

## 技术栈

- Python
- pandas / numpy
- scikit-learn
- XGBoost
- matplotlib / seaborn / wordcloud
- jieba
