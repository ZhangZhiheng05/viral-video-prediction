"""
特征工程模块 (无数据泄露版本)
功能：
1. 文本特征 - 标题长度、关键词、TF-IDF、情感分析、标签数量、描述长度等
2. 作者特征 - 频道影响力、粉丝数、历史投稿量、历史平均播放量、历史爆款率等
3. 时间特征 - 发布时间小时、星期几、是否深夜、是否周末
4. 热点关键词特征 - 爆款高频词命中数
5. 类别特征 - 视频分类编码
6. 定义爆款标签 - 播放量前20% = label=1

设计原则: 所有特征必须是"视频发布时即可获得的信息"
严禁使用任何"视频发布后才产生"的特征 (views, likes, comments等)
"""
import pandas as pd
import numpy as np
import re
import os
import json
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler


def detect_text_language(text):
    text = str(text) if not pd.isna(text) else ''
    if not text.strip():
        return 'unknown'
    counts = {
        'cjk': len(re.findall(r'[\u4e00-\u9fff]', text)),
        'jp': len(re.findall(r'[\u3040-\u30ff]', text)),
        'kr': len(re.findall(r'[\uac00-\ud7af]', text)),
        'ru': len(re.findall(r'[\u0400-\u04ff]', text)),
        'latin': len(re.findall(r'[A-Za-z]', text)),
    }
    dominant = max(counts, key=counts.get)
    if counts[dominant] == 0:
        return 'other'
    return dominant


def token_count_multilingual(text):
    text = str(text) if not pd.isna(text) else ''
    if not text.strip():
        return 0
    lang = detect_text_language(text)
    if lang in ['cjk', 'jp', 'kr']:
        cjk_chars = re.findall(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', text)
        latin_tokens = re.findall(r'[A-Za-z0-9]+', text)
        return len(cjk_chars) + len(latin_tokens)
    tokens = re.findall(r'\b\w+\b', text, flags=re.UNICODE)
    return len(tokens)


# ==========================================
#  中英文情感词典
# ==========================================
POSITIVE_WORDS = set([
    "精彩", "绝了", "太强", "无敌", "神作", "爆笑", "超神",
    "好看", "收藏", "推荐", "三连", "必看", "震撼", "惊艳",
    "牛逼", "最强", "完美", "良心", "赞", "爱了", "赢了",
    "疯狂", "燃", "炸裂", "封神", "离谱", "天秀",
    "amazing", "best", "awesome", "love", "great", "excellent", "wow",
    "incredible", "fantastic", "perfect", "beautiful", "epic",
    "must watch", "hilarious", "insane", "genius", "masterpiece",
    "new", "exclusive", "official", "premiere", "viral",
])

NEGATIVE_WORDS = set([
    "失望", "垃圾", "无聊", "烂", "差", "恶心", "无语",
    "尴尬", "难看", "不行", "翻车", "避雷", "别看了",
    "浪费时间", "一般", "失败", "遗憾",
    "bad", "terrible", "awful", "boring", "hate", "worst",
    "disappointing", "worst", "fail",
])


def extract_text_features(df, title_col='title', desc_col='description',
                         tags_col='tags'):
    """
    提取文本特征 - 全部是发布前可获取的标题和描述信息
    参数:
        df: DataFrame
        title_col: 标题列名
        desc_col: 描述列名
        tags_col: 标签列名
    返回:
        pd.DataFrame: 文本特征
    """
    features = pd.DataFrame(index=df.index)

    titles = df[title_col].fillna('')
    descs = df[desc_col].fillna('')

    # 标题长度
    features['title_char_len'] = titles.apply(len)

    features['title_token_count'] = titles.apply(token_count_multilingual)
    features['title_language_code'] = titles.apply(detect_text_language).map({
        'unknown': 0, 'latin': 1, 'cjk': 2, 'jp': 3, 'kr': 4, 'ru': 5, 'other': 6
    }).fillna(6).astype(int)
    features['title_is_latin'] = (features['title_language_code'] == 1).astype(int)
    features['title_is_cjk_family'] = features['title_language_code'].isin([2, 3, 4]).astype(int)
    features['title_is_russian'] = (features['title_language_code'] == 5).astype(int)
    features['title_non_ascii_ratio'] = titles.apply(
        lambda x: sum(1 for c in str(x) if ord(c) > 127) / (len(str(x)) + 1)
    )

    # 标题单词/词元数：英文按词，中文/日文/韩文按字符近似
    features['title_word_count'] = features['title_token_count']

    # 描述长度
    features['desc_char_len'] = descs.apply(len)

    features['desc_token_count'] = descs.apply(token_count_multilingual)
    features['desc_language_code'] = descs.apply(detect_text_language).map({
        'unknown': 0, 'latin': 1, 'cjk': 2, 'jp': 3, 'kr': 4, 'ru': 5, 'other': 6
    }).fillna(6).astype(int)

    # 描述单词/词元数：英文按词，中文/日文/韩文按字符近似
    features['desc_word_count'] = features['desc_token_count']

    # 标签数量
    def count_tags(tag_str):
        if pd.isna(tag_str) or str(tag_str).strip() == '':
            return 0
        tag_str = str(tag_str)
        if '|' in tag_str:
            return len([t for t in tag_str.split('|') if t.strip()])
        if ',' in tag_str:
            return len([t for t in tag_str.split(',') if t.strip()])
        return 1

    features['tag_count'] = df[tags_col].apply(count_tags)

    # 标题是否含问号 (疑问式标题)
    features['title_has_question'] = titles.apply(
        lambda x: 1 if ('?' in str(x) or '？' in str(x)) else 0
    )

    # 标题是否含感叹号
    features['title_has_exclamation'] = titles.apply(
        lambda x: 1 if ('!' in str(x) or '！' in str(x)) else 0
    )

    # 标题是否含数字
    features['title_has_number'] = titles.apply(
        lambda x: 1 if bool(re.search(r'\d', str(x))) else 0
    )

    # 标题中数字的个数
    features['title_number_count'] = titles.apply(
        lambda x: len(re.findall(r'\d+', str(x)))
    )

    # 大写字母比例 (英文特征，反映标题是否在"喊叫")
    def upper_ratio(text):
        text = str(text)
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return 0
        return sum(1 for c in letters if c.isupper()) / len(letters)

    features['title_upper_ratio'] = titles.apply(upper_ratio)

    # 标题是否全大写 (ALL CAPS 标题)
    def is_all_caps(text):
        text = str(text).strip()
        alpha_chars = [c for c in text if c.isalpha()]
        if len(alpha_chars) < 3:
            return 0
        return 1 if sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) > 0.8 else 0

    features['title_is_all_caps'] = titles.apply(is_all_caps)

    # 标题是否含方括号或圆括号 (常见于系列视频 "[EP1]" "(Part 2)")
    features['title_has_bracket'] = titles.apply(
        lambda x: 1 if ('[' in str(x) or ']' in str(x) or '(' in str(x) or ')' in str(x)) else 0
    )

    # 标题长度分类 (短标题<20, 中标题20-60, 长标题>60)
    features['title_is_short'] = (features['title_char_len'] < 20).astype(int)
    features['title_is_long'] = (features['title_char_len'] > 60).astype(int)

    return features


def extract_sentiment_features(df, title_col='title', desc_col='description'):
    """
    基于词典的情感分析 - 仅使用文本情感，不使用互动数据
    参数:
        df: DataFrame
        title_col: 标题列名
        desc_col: 描述列名
    返回:
        pd.DataFrame: 情感特征
    """
    features = pd.DataFrame(index=df.index)

    def analyze_sentiment(text):
        if pd.isna(text):
            return 0, 0, 0
        text_lower = str(text).lower()
        pos_count = sum(1 for w in POSITIVE_WORDS if w.lower() in text_lower)
        neg_count = sum(1 for w in NEGATIVE_WORDS if w.lower() in text_lower)
        total = pos_count + neg_count
        # 总情感词数量
        return pos_count, neg_count, total

    title_sent = df[title_col].apply(analyze_sentiment)
    features['title_pos_words'] = title_sent.apply(lambda x: x[0])
    features['title_neg_words'] = title_sent.apply(lambda x: x[1])
    features['title_total_sentiment'] = title_sent.apply(lambda x: x[2])
    # 情感极性: (pos-neg)/(total+1) 范围 [-1, 1]
    features['title_sentiment_polarity'] = (
        (features['title_pos_words'] - features['title_neg_words']) /
        (features['title_total_sentiment'] + 1)
    )
    # 是否有情感词
    features['title_has_sentiment'] = (features['title_total_sentiment'] > 0).astype(int)

    desc_sent = df[desc_col].apply(analyze_sentiment)
    features['desc_pos_words'] = desc_sent.apply(lambda x: x[0])
    features['desc_neg_words'] = desc_sent.apply(lambda x: x[1])
    features['desc_total_sentiment'] = desc_sent.apply(lambda x: x[2])
    features['desc_sentiment_polarity'] = (
        (features['desc_pos_words'] - features['desc_neg_words']) /
        (features['desc_total_sentiment'] + 1)
    )

    return features


def extract_trending_keyword_features(df, title_col='title', tags_col='tags',
                                       top_k=50):
    """
    提取热点关键词特征
    统计爆款视频标题中最高频的词汇，检查每条视频标题是否命中
    这模拟了"标题中是否包含当前热点关键词"
    参数:
        df: DataFrame
        title_col: 标题列名
        tags_col: 标签列名
        top_k: 取前k个高频词
    返回:
        pd.DataFrame: 热点关键词特征
        list: 热点关键词列表
    """
    features = pd.DataFrame(index=df.index)

    # 用所有标题做词频统计
    titles = df[title_col].fillna('').astype(str)
    tags = df[tags_col].fillna('').astype(str)

    # 合并标题和标签文本
    all_text = titles + ' ' + tags

    # 简单的单词提取
    try:
        cv = CountVectorizer(
            max_features=top_k,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=5
        )
        word_matrix = cv.fit_transform(all_text)
        word_names = cv.get_feature_names_out()
    except Exception:
        # 如果词太少，跳过
        return features, []

    # 每条视频命中了多少热点词
    features['trending_word_hits'] = np.array(word_matrix.sum(axis=1)).flatten()
    features['trending_word_ratio'] = features['trending_word_hits'] / (top_k + 1)

    # 是否命中任何热点词
    features['has_trending_words'] = (features['trending_word_hits'] > 0).astype(int)

    return features, list(word_names)


def extract_time_features(df, time_col='publish_time'):
    """
    提取时间特征 - 发布时可获取的时间信息
    参数:
        df: DataFrame
        time_col: 时间列名
    返回:
        pd.DataFrame: 时间特征
    """
    features = pd.DataFrame(index=df.index)

    if time_col not in df.columns:
        print(f"警告: 未找到时间列 '{time_col}'")
        return features

    time_series = pd.to_datetime(df[time_col], errors='coerce')

    features['publish_hour'] = time_series.dt.hour.fillna(-1).astype(int)
    features['publish_dayofweek'] = time_series.dt.dayofweek.fillna(-1).astype(int)
    features['is_weekend'] = (features['publish_dayofweek'] >= 5).astype(int)

    # 深夜 (22点-次日6点)
    features['is_late_night'] = (
        (features['publish_hour'] >= 22) | (features['publish_hour'] <= 6)
    ).astype(int)

    # 黄金时段 (12-14点 或 18-21点)
    features['is_prime_time'] = (
        ((features['publish_hour'] >= 12) & (features['publish_hour'] <= 14)) |
        ((features['publish_hour'] >= 18) & (features['publish_hour'] <= 21))
    ).astype(int)

    # 上午 (6-12点)
    features['is_morning'] = (
        (features['publish_hour'] >= 6) & (features['publish_hour'] < 12)
    ).astype(int)

    # 下午 (12-18点)
    features['is_afternoon'] = (
        (features['publish_hour'] >= 12) & (features['publish_hour'] < 18)
    ).astype(int)

    # 晚上 (18-24点)
    features['is_evening'] = (
        (features['publish_hour'] >= 18) & (features['publish_hour'] < 24)
    ).astype(int)

    features['publish_month'] = time_series.dt.month.fillna(-1).astype(int)

    # 是否工作日
    features['is_workday'] = (features['publish_dayofweek'] < 5).astype(int)

    return features


def extract_author_features(df, author_name_col='channel_title',
                            fans_col=None, archive_col=None,
                            following_col=None, source='youtube'):
    """
    提取作者/频道特征 - 视频发布时即可获得

    跨平台统一特征名:
      author_influence      - 作者影响力 (YouTube:上热门频次, B站:粉丝数)
      author_content_volume - 作者内容量 (B站:投稿量)
      author_name_len       - 作者名长度
      author_video_count    - 历史视频数
      author_is_top         - 是否头部作者 (前10%)

    注意: author_avg_views 和 author_viral_rate 已移除
    原因: 由 views/label 计算而来, 存在标签泄露
    替代: author_influence + author_video_count 间接反映
    """
    features = pd.DataFrame(index=df.index)

    if author_name_col in df.columns:
        features['author_name_len'] = df[author_name_col].fillna('').apply(len)

    if source == 'youtube':
        if author_name_col in df.columns:
            channel_counts = df[author_name_col].value_counts()
            trending_count = df[author_name_col].map(channel_counts)

            features['author_influence'] = np.log1p(trending_count)
            features['author_video_count'] = trending_count

        threshold = features['author_influence'].quantile(0.90)
        features['author_is_top'] = (features['author_influence'] >= threshold).astype(int)

    elif source == 'bilibili':
        if fans_col and fans_col in df.columns:
            fans = pd.to_numeric(df[fans_col], errors='coerce').fillna(0)
            features['author_influence'] = np.log1p(fans)

        if archive_col and archive_col in df.columns:
            archive = pd.to_numeric(df[archive_col], errors='coerce').fillna(0)
            features['author_content_volume'] = np.log1p(archive)
            features['author_video_count'] = archive

        if following_col and following_col in df.columns:
            following = pd.to_numeric(df[following_col], errors='coerce').fillna(0)
            features['author_following_log'] = np.log1p(following)

        # 历史平均播放量和历史爆款率已移除 (标签泄露)
        # 这些信息由 author_influence 间接反映

        # 是否头部作者
        threshold = features['author_influence'].quantile(0.90)
        features['author_is_top'] = (features['author_influence'] >= threshold).astype(int)

    return features


def extract_video_meta_features(df, duration_col=None, cover_col=None):
    """
    提取视频元数据特征 - 发布前即可获得
    参数:
        df: DataFrame
        duration_col: 时长列名
        cover_col: 是否有封面列名
    返回:
        pd.DataFrame: 元数据特征
    """
    features = pd.DataFrame(index=df.index)

    if duration_col and duration_col in df.columns:
        features['duration_seconds'] = pd.to_numeric(
            df[duration_col], errors='coerce').fillna(0)

        # 视频类型分类: 短视频(<60s), 中视频(60-600s), 长视频(>600s)
        features['is_short_video'] = (features['duration_seconds'] < 60).astype(int)
        features['is_long_video'] = (features['duration_seconds'] > 600).astype(int)

        # 时长取对数
        features['duration_log'] = np.log1p(features['duration_seconds'])

    if cover_col and cover_col in df.columns:
        features['has_cover'] = pd.to_numeric(
            df[cover_col], errors='coerce').fillna(0).astype(int)

    return features


def extract_category_features(df, cat_col='category_name'):
    """
    提取类别与国家/平台来源特征 - 对分类名称和国家代码进行标签编码
    参数:
        df: DataFrame
        cat_col: 分类列名
    返回:
        pd.DataFrame: 类别特征
        dict: 编码器对象
    """
    features = pd.DataFrame(index=df.index)
    encoders = {}

    if cat_col not in df.columns or df[cat_col].isna().all():
        features['category_encoded'] = 0
    else:
        le = LabelEncoder()
        cat_values = df[cat_col].fillna('Unknown')
        features['category_encoded'] = le.fit_transform(cat_values)
        encoders['category_encoder'] = le

    if 'country' in df.columns:
        country_le = LabelEncoder()
        country_values = df['country'].fillna('Unknown').astype(str)
        features['country_encoded'] = country_le.fit_transform(country_values)
        encoders['country_encoder'] = country_le
        top_countries = country_values.value_counts().head(10).index
        for country in top_countries:
            safe_country = re.sub(r'\W+', '_', country)
            features[f'country_{safe_country}'] = (country_values == country).astype(int)

    return features, encoders if encoders else None


def extract_tfidf_features(df, text_col='title', max_features=100, stop_words=None):
    """
    提取 TF-IDF 文本特征
    参数:
        df: DataFrame
        text_col: 文本列名
        max_features: 最大特征数
        stop_words: 停用词
    返回:
        pd.DataFrame: TF-IDF特征
        TfidfVectorizer: 向量化器
    """
    texts = df[text_col].fillna('').astype(str).tolist()

    if stop_words is None:
        stop_words = 'english'

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words=stop_words,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = [f'tfidf_{n}' for n in vectorizer.get_feature_names_out()]
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        index=df.index,
        columns=feature_names
    )

    print(f"TF-IDF 特征: {len(feature_names)} 个")
    return tfidf_df, vectorizer


def define_label(df, views_col='views', threshold_percentile=80,
                 group_col='country'):
    """
    定义爆款潜力标签。
    YouTube多国家数据优先采用国家内播放量前20%作为爆款潜力标签，
    避免大市场国家因绝对播放量更高而天然占优。
    B站等无country字段数据采用全局前20%。
    """
    if group_col in df.columns and df[group_col].nunique(dropna=True) > 1:
        thresholds = df.groupby(group_col)[views_col].transform(
            lambda x: x.quantile(threshold_percentile / 100.0)
        )
        label = (df[views_col] >= thresholds).astype(int)
        group_summary = df.assign(_label=label).groupby(group_col).agg(
            样本数=(views_col, 'count'),
            爆款数=('_label', 'sum'),
            爆款率=('_label', 'mean')
        )
        print(f"爆款标签: 按 {group_col} 组内前 {100 - threshold_percentile}% 定义")
        print(group_summary.round(3).to_string())
    else:
        threshold = df[views_col].quantile(threshold_percentile / 100.0)
        label = (df[views_col] >= threshold).astype(int)
        print(f"爆款阈值: {threshold:,.0f} 次播放")

    print(f"爆款视频: {label.sum():,} 条 ({label.mean()*100:.1f}%)")
    print(f"非爆款视频: {(label == 0).sum():,} 条 ({(1-label.mean())*100:.1f}%)")
    return label


def define_bilibili_viral_label(df, views_col='final_view_count', threshold_percentile=80):
    """基于最终播放量分位数定义 B站时间序列爆款标签。"""
    threshold = df[views_col].quantile(threshold_percentile / 100.0)
    label = (df[views_col] >= threshold).astype(int)
    print(f"B站时间序列爆款阈值: {threshold:,.0f} 次播放")
    print(f"爆款视频: {label.sum():,} 条 ({label.mean()*100:.1f}%)")
    print(f"非爆款视频: {(label == 0).sum():,} 条 ({(1-label.mean())*100:.1f}%)")
    return label, threshold


def _load_series(value):
    if isinstance(value, str):
        return [float(v) for v in json.loads(value)]
    if isinstance(value, list):
        return [float(v) for v in value]
    return []


def _value_at_or_before(times, values, cutoff):
    valid = [(t, v) for t, v in zip(times, values) if t <= cutoff]
    if not valid:
        return values[0]
    return valid[-1][1]


def _window_velocity(times, values, start, end):
    if end <= start:
        return 0.0
    start_value = _value_at_or_before(times, values, start)
    end_value = _value_at_or_before(times, values, end)
    return max(end_value - start_value, 0.0) / ((end - start) / 3600.0)


def run_bilibili_timeseries_feature_engineering(df, early_hours=24, threshold_percentile=80):
    """使用早期播放/弹幕/评论走势预测最终是否爆款。"""
    rows = []
    valid_indices = []
    window_seconds = early_hours * 3600

    for idx, row in df.iterrows():
        times = _load_series(row['time_series'])
        views = _load_series(row['view_series'])
        danmaku = _load_series(row['danmaku_series'])
        replies = _load_series(row['reply_series'])
        length = min(len(times), len(views), len(danmaku), len(replies))
        if length < 2:
            continue

        times = times[:length]
        views = views[:length]
        danmaku = danmaku[:length]
        replies = replies[:length]
        start = times[0]
        cutoff = start + window_seconds
        if times[-1] < cutoff:
            continue

        first_view = views[0]
        first_danmaku = danmaku[0]
        first_reply = replies[0]
        view_at_window = _value_at_or_before(times, views, cutoff)
        danmaku_at_window = _value_at_or_before(times, danmaku, cutoff)
        reply_at_window = _value_at_or_before(times, replies, cutoff)
        view_delta = max(view_at_window - first_view, 0.0)
        danmaku_delta = max(danmaku_at_window - first_danmaku, 0.0)
        reply_delta = max(reply_at_window - first_reply, 0.0)
        half = start + window_seconds / 2
        first_half_velocity = _window_velocity(times, views, start, half)
        second_half_velocity = _window_velocity(times, views, half, cutoff)
        early_points = sum(1 for t in times if t <= cutoff)
        publish_dt = datetime.fromtimestamp(start)

        rows.append({
            'views_at_24h': view_at_window,
            'danmaku_at_24h': danmaku_at_window,
            'reply_at_24h': reply_at_window,
            'view_delta_24h': view_delta,
            'danmaku_delta_24h': danmaku_delta,
            'reply_delta_24h': reply_delta,
            'log_views_at_24h': np.log1p(view_at_window),
            'log_view_delta_24h': np.log1p(view_delta),
            'views_per_hour_24h': view_delta / early_hours,
            'danmaku_per_hour_24h': danmaku_delta / early_hours,
            'reply_per_hour_24h': reply_delta / early_hours,
            'view_acceleration_24h': second_half_velocity - first_half_velocity,
            'danmaku_view_ratio_24h': danmaku_at_window / (view_at_window + 1),
            'reply_view_ratio_24h': reply_at_window / (view_at_window + 1),
            'reply_danmaku_ratio_24h': reply_at_window / (danmaku_at_window + 1),
            'early_observation_points': early_points,
            'observation_hours_total': row.get('observation_hours', 0),
            'series_len': row.get('series_len', 0),
            'start_hour': publish_dt.hour,
            'start_dayofweek': publish_dt.weekday(),
            'start_is_weekend': int(publish_dt.weekday() >= 5),
            'start_is_prime_time': int(18 <= publish_dt.hour <= 23),
        })
        valid_indices.append(idx)

    features = pd.DataFrame(rows, index=valid_indices).fillna(0)
    aligned_df = df.loc[valid_indices].copy()
    labels, threshold = define_bilibili_viral_label(
        aligned_df, threshold_percentile=threshold_percentile
    )
    labels.index = features.index
    print(f"B站时间序列特征矩阵: {features.shape[0]} 行 x {features.shape[1]} 列")
    return features, labels, {'viral_threshold': threshold, 'early_hours': early_hours}


def build_feature_matrix(*feature_dfs):
    """
    将所有特征拼合成最终特征矩阵。会自动过滤掉空DataFrame
    参数:
        *feature_dfs: 各特征DataFrame
    返回:
        pd.DataFrame: 完整特征矩阵
    """
    valid_dfs = [f for f in feature_dfs if f is not None and len(f.columns) > 0]
    feature_matrix = pd.concat(valid_dfs, axis=1)
    feature_matrix = feature_matrix.fillna(0)

    # 移除常数列
    constant_cols = [col for col in feature_matrix.columns
                     if feature_matrix[col].nunique() <= 1]
    if constant_cols:
        feature_matrix = feature_matrix.drop(columns=constant_cols)
        print(f"移除 {len(constant_cols)} 个常数列")

    print(f"最终特征矩阵: {feature_matrix.shape[0]} 行 x {feature_matrix.shape[1]} 列")
    return feature_matrix


def run_feature_engineering(df, source='youtube', use_tfidf=True,
                            tfidf_max_features=80):
    """
    一键运行所有特征工程 (无数据泄露版本)
    参数:
        df: 清洗后的 DataFrame
        source: 数据来源 ('youtube' 或 'bilibili')
        use_tfidf: 是否使用 TF-IDF
        tfidf_max_features: TF-IDF 最大特征数
    返回:
        feature_matrix: 完整特征矩阵
        label: 标签序列
        feature_objects: 包含各种转换器的字典

    注意: author_viral_rate 和 author_avg_views 被移除
    因为它们由 label(views) 计算而来, 存在标签泄露
    author_influence 和 author_video_count 间接反映了这些信息
    """
    print("=" * 60)
    print(f"特征工程开始 [数据来源: {source}]")
    print("=" * 60)
    print("设计原则: 仅使用视频发布时可获取的特征，无数据泄露")

    feature_objects = {}

    # 1. 文本特征
    print("\n[1/6] 提取文本特征...")
    text_features = extract_text_features(df)
    print(f"  文本特征: {text_features.shape[1]} 个")

    # 2. 情感特征
    print("[2/6] 提取情感特征...")
    sent_features = extract_sentiment_features(df)
    print(f"  情感特征: {sent_features.shape[1]} 个")

    # 3. 热点关键词特征
    print("[3/6] 提取热点关键词特征...")
    trending_features, trending_words = extract_trending_keyword_features(df)
    if trending_words:
        feature_objects['trending_words'] = trending_words
    print(f"  热点关键词特征: {trending_features.shape[1]} 个")

    # 4. 时间特征
    print("[4/6] 提取时间特征...")
    time_features = extract_time_features(df)
    print(f"  时间特征: {time_features.shape[1]} 个")

    # 5. 类别/国家特征
    print("[5/6] 提取类别与国家特征...")
    cat_features, label_encoder = extract_category_features(df)
    if label_encoder:
        feature_objects.update(label_encoder)
    print(f"  类别/国家特征: {cat_features.shape[1]} 个")

    # 6. 作者/频道特征 (纯发布前特征, 无标签泄露)
    print("[6/6] 提取作者特征...")
    if source == 'bilibili':
        author_features = extract_author_features(
            df, author_name_col='author',
            fans_col='author_fans',
            archive_col='author_archive_count',
            following_col='author_following',
            source='bilibili'
        )
        meta_features = extract_video_meta_features(
            df, duration_col='duration', cover_col='has_cover'
        )
    else:
        author_features = extract_author_features(
            df, author_name_col='channel_title', source='youtube'
        )
        meta_features = None

    print(f"  作者特征: {author_features.shape[1]} 个")
    if meta_features is not None:
        print(f"  元数据特征: {meta_features.shape[1]} 个")

    # 7. TF-IDF
    tfidf_features = None
    if use_tfidf:
        print("[7/7] 提取 TF-IDF 文本特征...")
        tfidf_features, tfidf_vectorizer = extract_tfidf_features(
            df, max_features=tfidf_max_features
        )
        feature_objects['tfidf_vectorizer'] = tfidf_vectorizer

    # 8. 拼接特征矩阵
    print("\n拼接特征矩阵...")
    feature_matrix = build_feature_matrix(
        text_features, sent_features, trending_features,
        time_features, cat_features, author_features,
        meta_features, tfidf_features
    )

    # 9. 定义标签
    print("\n定义爆款标签...")
    label = define_label(df)

    feature_objects['feature_names'] = feature_matrix.columns.tolist()

    # 打印各类特征数量汇总
    print(f"\n特征来源汇总:")
    print(f"  文本特征:      {text_features.shape[1]} 维")
    print(f"  情感特征:      {sent_features.shape[1]} 维")
    print(f"  热点关键词:    {trending_features.shape[1]} 维")
    print(f"  时间特征:      {time_features.shape[1]} 维")
    print(f"  类别/国家特征: {cat_features.shape[1]} 维")
    print(f"  作者特征:      {author_features.shape[1]} 维")
    if meta_features is not None:
        print(f"  元数据特征:    {meta_features.shape[1]} 维")
    if tfidf_features is not None:
        print(f"  TF-IDF特征:    {tfidf_features.shape[1]} 维")
    print(f"  ────────────────────")
    print(f"  总计:          {feature_matrix.shape[1]} 维")

    print("\n特征工程完成!")
    return feature_matrix, label, feature_objects


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")

    yt_path = os.path.join(OUTPUT_DIR, "youtube_processed.csv")
    if os.path.exists(yt_path):
        df = pd.read_csv(yt_path)
        print(f"加载 YouTube 数据: {len(df)} 条")
        X, y, objects = run_feature_engineering(df, source='youtube',
                                                 use_tfidf=True,
                                                 tfidf_max_features=80)
        result = X.copy()
        result['label'] = y
        result.to_csv(os.path.join(OUTPUT_DIR, "features_labeled.csv"),
                      index=False, encoding='utf-8-sig')
        print("特征矩阵已保存")
    else:
        print("请先运行 data_preprocessing.py 预处理数据")