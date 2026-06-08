# 爆款视频预测系统

面向内容平台冷启动和早期运营筛选的爆款视频预测项目。项目包含两个相互区分的任务：

- **发布前冷启动预测**：只使用标题、标签、发布时间、分类、国家和创作者历史表现等发布前元数据，预测视频成为爆款的概率。
- **发布后早期走势验证**：使用 B 站视频发布后 1 小时内的增长率、互动比例和速度变化，预测最终播放量是否进入样本前 20%，用于补充真实非爆款样本和验证排序能力。

## 核心结果

### YouTube 发布前元数据预测

| 模型 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6063 | 0.2717 | 0.5764 | 0.3693 | 0.6347 |
| Random Forest | 0.8193 | 0.5442 | 0.5942 | 0.5681 | 0.8281 |
| XGBoost | 0.7818 | 0.4688 | 0.6836 | 0.5562 | **0.8299** |

### B 站样本偏差诊断与补充验证

旧的 B 站热搜迁移验证 ROC-AUC 约为 `0.5298`，主要原因是热搜数据缺少真实低播放负样本，不适合用作强泛化评估。

新增的 B 站 10,000 视频时间序列验证按最终播放量前 20% 定义爆款，清洗后得到 9,999 条有效视频，爆款阈值约为 `44,810` 次播放。当前实验主动移除 `views_at_window`、`log_views`、`views_per_hour` 等播放绝对规模特征，只使用 1 小时窗口内的增长率、互动比例和速度变化。

| 切分 | 最佳模型 | ROC-AUC | PR-AUC | Precision@Top10% |
| --- | --- | ---: | ---: | ---: |
| 随机分层切分 | XGBoost | 0.8329 | 0.5889 | 0.7000 |
| 时间切分 | XGBoost | 0.8151 | 0.5287 | 0.5900 |

该 B 站数据的首次观测播放量 / 最终播放量中位数约为 `99.75%`，所以不能直接使用播放绝对值作为特征。去掉近似答案特征后，时间切分 ROC-AUC 从虚高的 `1.0000` 回落到更可信的 `0.8151`，更接近真正的早期走势预测。

## 快速运行

安装依赖：

```bash
pip install -r requirements.txt
```

单条业务预测演示：

```bash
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

## 主要文件

```text
project/
├── main.py
├── business_predictor.py
├── input_samples.csv
├── requirements.txt
├── preprocessing/
├── feature_engineering/
├── models/
│   ├── train.py
│   ├── time_validation.py
│   └── bilibili_timeseries_validation.py
├── visualization/
└── output/
    ├── best_model.pkl
    ├── features_labeled.csv
    ├── analysis_report.txt
    ├── bilibili_timeseries_validation.txt
    ├── bilibili_timeseries_model_comparison.csv
    └── figures/
```

## 方法说明

标签定义：

- YouTube：按国家内播放量前 20% 定义为爆款潜力视频。
- B 站热搜：仅作为弱标签迁移验证参考，不作为强 AUC 证据。
- B 站时间序列：按最终播放量前 20% 构造标签，补充真实低播放负样本。

特征设计：

- 发布前模型：标题、描述、标签、发布时间、分类、国家、创作者历史表现等。
- 时间序列模型：1 小时窗口内的播放增长率、弹幕增长率、评论增长率、速度变化、互动比例、观测密度和首次观测时间；不使用播放量绝对值。

## 技术栈

- Python
- pandas / numpy
- scikit-learn
- XGBoost
- matplotlib / seaborn / wordcloud
- jieba
