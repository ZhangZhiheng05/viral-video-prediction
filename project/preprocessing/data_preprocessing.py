"""
数据预处理模块
功能：
1. 加载并合并 YouTube 多国历史数据
2. 分类ID映射到分类名称
3. 数据清洗与格式化
4. 加载并预处理 B站实时数据
"""
import pandas as pd
import numpy as np
import json
import os
import glob


def _as_numeric_list(value):
    if not isinstance(value, list):
        return []
    return [float(v) for v in value if pd.notna(v)]


def load_category_mapping(category_dir, country_code):
    """
    加载 YouTube 分类ID到分类名称的映射
    参数:
        category_dir: 分类JSON文件所在目录
        country_code: 国家代码，如 'US', 'GB'
    返回:
        dict: {category_id: category_name} 映射字典
    """
    json_path = os.path.join(category_dir, f"{country_code}_category_id.json")
    if not os.path.exists(json_path):
        print(f"警告: 分类文件不存在: {json_path}")
        return {}
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        mapping = {}
        for item in data.get('items', []):
            mapping[int(item['id'])] = item['snippet']['title']
        return mapping
    except Exception as e:
        print(f"加载分类映射出错: {e}")
        return {}


def load_youtube_data(youtube_dir):
    """
    加载并合并所有国家的 YouTube 热门视频数据
    参数:
        youtube_dir: YouTube 数据目录
    返回:
        pd.DataFrame: 合并后的数据框
    """
    csv_files = glob.glob(os.path.join(youtube_dir, "*videos.csv"))
    if not csv_files:
        print(f"错误: 在 {youtube_dir} 中未找到 CSV 文件")
        return pd.DataFrame()

    df_list = []
    for csv_path in csv_files:
        country_code = os.path.basename(csv_path)[:2]
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='latin-1')

        df['country'] = country_code

        category_mapping = load_category_mapping(youtube_dir, country_code)
        if category_mapping:
            df['category_name'] = df['category_id'].map(category_mapping)

        df_list.append(df)
        print(f"  加载 {os.path.basename(csv_path)}: {len(df)} 条记录")

    merged_df = pd.concat(df_list, ignore_index=True)
    print(f"\n合并完成，总计: {len(merged_df)} 条 YouTube 视频记录")
    return merged_df


def preprocess_youtube(df):
    """
    清洗和预处理 YouTube 数据
    参数:
        df: 原始 YouTube DataFrame
    返回:
        pd.DataFrame: 清洗后的 DataFrame
    """
    df = df.copy()

    # 移除重复行(基于 video_id)
    initial_count = len(df)
    df = df.drop_duplicates(subset=['video_id'])
    print(f"去重: {initial_count} -> {len(df)} 条 (移除 {initial_count - len(df)} 条重复)")

    # 删除 video_error_or_removed 相关的行(如果有标记的话)
    if 'video_error_or_removed' in df.columns:
        df = df[df['video_error_or_removed'] != True]
        print(f"移除错误/删除视频后: {len(df)} 条")

    # 转换 publish_time 为 datetime
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')

    # 转换 trending_date 格式: "17.14.11" -> datetime
    def parse_trending_date(val):
        try:
            parts = str(val).split('.')
            return pd.Timestamp(f"20{parts[0]}-{parts[1]:0>2}-{parts[2]:0>2}")
        except Exception:
            return pd.NaT

    df['trending_date_dt'] = df['trending_date'].apply(parse_trending_date)

    # 确保数值列为数值类型
    numeric_cols = ['views', 'likes', 'dislikes', 'comment_count']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # 删除关键字段缺失的行
    df = df.dropna(subset=['title', 'views'])
    print(f"删除关键字段缺失后: {len(df)} 条")

    # tags 字段处理: 如果为 NaN, 填充为空字符串
    df['tags'] = df['tags'].fillna('')
    df['description'] = df['description'].fillna('')

    print(f"\n最终 YouTube 预处理数据: {len(df)} 条")
    return df


def load_bilibili_data(bilibili_dir):
    """
    加载并合并 B站 实时热门视频数据
    参数:
        bilibili_dir: B站数据目录
    返回:
        pd.DataFrame: 合并后的数据框
    """
    csv_files = glob.glob(os.path.join(bilibili_dir, "*.csv"))
    if not csv_files:
        print(f"错误: 在 {bilibili_dir} 中未找到 CSV 文件")
        return pd.DataFrame()

    df_list = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='gbk')
        df_list.append(df)
        print(f"  加载 {os.path.basename(csv_path)}: {len(df)} 条记录")

    merged_df = pd.concat(df_list, ignore_index=True)
    # 去除完全重复的行
    merged_df = merged_df.drop_duplicates()
    print(f"\nB站数据合并完成，总计: {len(merged_df)} 条记录")
    return merged_df


def preprocess_bilibili(df):
    """
    清洗和预处理 B站数据
    参数:
        df: 原始 B站 DataFrame
    返回:
        pd.DataFrame: 清洗后的 DataFrame
    """
    df = df.copy()

    # 确保数值列为数值类型
    numeric_cols = ['view', 'like', 'coin', 'favorite', 'share',
                    'comment', 'danmaku', 'duration', 'author_fans',
                    'author_following', 'author_archive_count', 'author_article_count']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # 转换发布时间
    if 'pubdate_str' in df.columns:
        df['publish_time'] = pd.to_datetime(df['pubdate_str'], errors='coerce')
    elif 'pubdate' in df.columns:
        df['publish_time'] = pd.to_datetime(df['pubdate'], unit='s', errors='coerce')

    # 填充缺失文本
    for col in ['title', 'description', 'tag_names']:
        if col in df.columns:
            df[col] = df[col].fillna('')

    # tag_names 重命名为 tags (统一字段名)
    if 'tag_names' in df.columns and 'tags' not in df.columns:
        df['tags'] = df['tag_names']

    # 统一列名：将 B站字段映射为与 YouTube 一致的名称
    column_mapping = {
        'view': 'views',
        'like': 'likes',
        'comment': 'comment_count',
        'share': 'shares',
        'tname': 'category_name'
    }
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns and new_col not in df.columns:
            df[new_col] = df[old_col]

    # B站特有的互动字段
    if 'coin' in df.columns:
        df['coins'] = df['coin']
    if 'favorite' in df.columns:
        df['favorites'] = df['favorite']
    if 'danmaku' in df.columns:
        df['danmaku_count'] = df['danmaku']

    print(f"最终 B站预处理数据: {len(df)} 条")
    return df


def load_bilibili_timeseries_json(json_path):
    """加载 Universal Scaling B站视频时间序列 JSON。"""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"B站时间序列数据不存在: {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    print(f"加载 B站时间序列 JSON: {len(df):,} 条记录")
    return df


def preprocess_bilibili_timeseries(df, early_hours=24):
    """清洗 B站时间序列数据，保留一行一个视频的累计曲线。"""
    cleaned = []
    dropped = 0
    min_observation_seconds = early_hours * 3600

    for _, row in df.iterrows():
        times = _as_numeric_list(row.get('Time'))
        views = _as_numeric_list(row.get('ViewCount'))
        danmaku = _as_numeric_list(row.get('DanmakuCount'))
        replies = _as_numeric_list(row.get('ReplyCount'))

        length = min(len(times), len(views), len(danmaku), len(replies))
        if length < 2:
            dropped += 1
            continue

        frame = pd.DataFrame({
            'time': times[:length],
            'view': views[:length],
            'danmaku': danmaku[:length],
            'reply': replies[:length],
        }).dropna().sort_values('time')

        if len(frame) < 2:
            dropped += 1
            continue

        frame[['view', 'danmaku', 'reply']] = frame[['view', 'danmaku', 'reply']].clip(lower=0).cummax()
        start_time = float(frame['time'].iloc[0])
        end_time = float(frame['time'].iloc[-1])
        observation_hours = (end_time - start_time) / 3600
        if end_time - start_time < min_observation_seconds:
            dropped += 1
            continue

        cleaned.append({
            'bilibili_id': row.get('BilibiliID'),
            'uid': row.get('UID'),
            'start_time': start_time,
            'end_time': end_time,
            'observation_hours': observation_hours,
            'series_len': len(frame),
            'time_series': json.dumps(frame['time'].tolist(), ensure_ascii=False),
            'view_series': json.dumps(frame['view'].tolist(), ensure_ascii=False),
            'danmaku_series': json.dumps(frame['danmaku'].tolist(), ensure_ascii=False),
            'reply_series': json.dumps(frame['reply'].tolist(), ensure_ascii=False),
            'final_view_count': float(frame['view'].iloc[-1]),
            'final_danmaku_count': float(frame['danmaku'].iloc[-1]),
            'final_reply_count': float(frame['reply'].iloc[-1]),
        })

    result = pd.DataFrame(cleaned)
    print(f"B站时间序列清洗完成: {len(result):,} 条有效记录, 过滤 {dropped:,} 条")
    return result


def align_features(youtube_df, bilibili_df):
    """
    对齐 YouTube 和 B站 的特征列，使两个平台的字段名称一致以便后续分析
    返回对齐后的两个 DataFrame
    """
    # 公共字段
    common_cols = ['title', 'category_name', 'publish_time',
                   'views', 'likes', 'comment_count', 'description',
                   'tags']

    # 确保这些字段在两边都存在
    bilibili_df = bilibili_df.copy()
    youtube_df = youtube_df.copy()

    # B站 tags 映射
    if 'tag_names' in bilibili_df.columns and 'tags' not in bilibili_df.columns:
        bilibili_df['tags'] = bilibili_df['tag_names']

    # 填充缺失的公共列
    for col in common_cols:
        if col not in bilibili_df.columns:
            bilibili_df[col] = ''
        if col not in youtube_df.columns:
            youtube_df[col] = ''

    print("特征对齐完成")
    return youtube_df, bilibili_df


def save_processed_data(df, filename, output_dir):
    """保存处理后的数据"""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f"数据已保存至: {path}")


if __name__ == "__main__":
    # 测试预处理模块
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "..")
    YOUTUBE_DIR = os.path.join(DATA_DIR, "youtube")
    BILIBILI_DIR = os.path.join(DATA_DIR, "bilibili")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")

    print("=" * 60)
    print("YouTube 数据预处理")
    print("=" * 60)
    yt_raw = load_youtube_data(YOUTUBE_DIR)
    yt_clean = preprocess_youtube(yt_raw)
    save_processed_data(yt_clean, "youtube_processed.csv", OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("B站数据预处理")
    print("=" * 60)
    bl_raw = load_bilibili_data(BILIBILI_DIR)
    bl_clean = preprocess_bilibili(bl_raw)
    save_processed_data(bl_clean, "bilibili_processed.csv", OUTPUT_DIR)