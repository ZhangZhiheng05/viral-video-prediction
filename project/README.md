# 爆款视频预测系统

## 项目概述

**研究问题**: 视频发布后能否成为爆款，在发布前就可以预测吗？

**解决方案**: 构建了一个基于视频发布初始特征的爆款潜力预测系统，使用 YouTube 184,234 条历史数据训练模型，并用 B站 4,606 条实时热搜数据进行跨平台泛化验证。

**核心成果**: XGBoost 模型 ROC-AUC 达到 **0.8299**，证明仅凭发布前可获取的特征（标题、发布时间、分类、UP主信息等），可以有效预测视频的爆款潜力。

---

## 技术架构

```
YouTube 历史数据 (184,234 条)
    │
    ▼
数据预处理 ──→ 特征工程 (60维) ──→ 模型训练 (XGBoost 最佳)
                                              │
B站热搜数据 (4,606 条)  ──────────────────────→ 跨平台验证
```

---

## 核心亮点

### 1. 严格避免数据泄露

| 允许使用的特征 | 禁用的发布后数据 |
|--------------|---------------|
| 标题文本、描述、标签 | 播放量、点赞数 |
| 发布时间（小时/星期/时段） | 评论数、收藏数 |
| 视频分类、国家编码 | 分享数、弹幕数 |
| UP主影响力、历史视频数 | 任何互动指标 |

标签定义：YouTube 按国家内播放量前 20% 定义为"爆款潜力"，B站 按热搜样本内部前 20% 作弱标签。

### 2. 60维可解释手工特征

- **文本特征** (31维): 标题长度、符号统计、标签数量、多语言词元
- **语言特征** (6维): 标题语言类型、非ASCII字符比例
- **情感特征** (9维): 积极/消极词统计与极性
- **时间特征** (8维): 发布小时、星期几、是否黄金时段、是否深夜/周末
- **类别特征** (1维): 视频分类编码
- **国家特征** (11维): 国家编码 + 主要国家独热编码
- **UP主特征** (4维): 影响力、视频数、名称长度、头部标记

### 3. 模型对比结果

| 模型 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.6063 | 0.2717 | 0.5764 | 0.3693 | 0.6347 |
| Random Forest | 0.8193 | 0.5442 | 0.5942 | 0.5681 | 0.8281 |
| **XGBoost** | 0.7818 | 0.4688 | 0.6836 | 0.5562 | **0.8299** |

### 4. 跨平台泛化验证（核心创新点）

将 YouTube 上训练的模型直接用于 B站热搜数据，验证热度规律的可迁移性：
- ROC-AUC = 0.5298 > 0.5，说明模型学到了跨平台通用规律
- 受限于 B站数据全为热门视频、平台生态差异，迁移效果有限但具有科学意义

### 5. 特征重要性发现

**Random Forest Top 5**:
1. category_encoded (0.0719) - 视频分类
2. author_video_count (0.0685) - UP主历史视频数
3. author_influence (0.0668) - UP主影响力
4. author_name_len (0.0594) - UP主名称长度
5. title_upper_ratio (0.0524) - 标题大写比例

**XGBoost Top 5**:
1. title_is_cjk_family (0.0719) - 是否为中文/日文/韩文
2. category_encoded (0.0543) - 视频分类
3. country_FR (0.0481) - 法国
4. country_DE (0.0473) - 德国
5. title_is_russian (0.0464) - 是否为俄语

---

## 目录结构

```
project/
├── main.py                      # 主程序入口
├── business_predictor.py        # 业务预测接口（单条/批量预测）
├── predict_demo.py              # 演示入口
├── input_samples.csv            # 批量预测样例数据
├── requirements.txt             # 依赖包
├── preprocessing/               # 数据预处理模块
│   └── data_preprocessing.py
├── feature_engineering/         # 特征工程模块
│   └── feature_engineering.py
├── models/                      # 模型训练模块
│   ├── train.py                 # 模型训练与评估
│   └── time_validation.py       # 时间切分验证
├── visualization/               # 可视化模块
│   └── plots.py
└── output/                      # 输出目录
    ├── figures/                 # 生成的图表
    ├── best_model.pkl           # 最佳模型
    └── analysis_report.txt      # 完整分析报告
```

---

## 快速运行

```bash
# 安装依赖
pip install -r requirements.txt

# 完整训练+评估+图表生成
python main.py

# 单条预测演示
python business_predictor.py --demo

# 批量预测
python business_predictor.py --input input_samples.csv --output output/business_predictions.csv

# 时间切分验证（更严格的验证方式）
python models/time_validation.py
```

---

## 数据来源

- **YouTube**: Kaggle "Trending YouTube Video Statistics"，覆盖 10 个国家，清洗后 184,234 条
- **B站**: 自行爬取的热搜/热门榜数据，4,606 条记录，约 2,345 个唯一视频

---

## 技术栈

- **数据处理**: pandas, numpy
- **特征工程**: jieba (中文分词), nltk (英文分词), 情感词典
- **机器学习**: scikit-learn, XGBoost
- **可视化**: matplotlib, seaborn, wordcloud
