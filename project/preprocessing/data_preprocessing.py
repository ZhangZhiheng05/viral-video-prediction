"""
数据预处理模块
功能：
1. 加载并合并 YouTube 多国历史数据
2. 分类ID映射到分类名称
3. 数据清洗与格式化
"""
import pandas as pd
import numpy as np
import json
import os
import glob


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


def save_processed_data(df, filename, output_dir):
    """
    保存预处理后的数据
    参数:
        df: DataFrame
        filename: 文件名
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, filename)
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"预处理数据已保存至: {save_path}")
    return save_path


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    YOUTUBE_DIR = os.path.join(os.path.dirname(BASE_DIR), "youtube")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_youtube_data(YOUTUBE_DIR)
    if len(df) > 0:
        df_clean = preprocess_youtube(df)
        save_processed_data(df_clean, "youtube_processed.csv", OUTPUT_DIR)
    else:
        print("未能加载 YouTube 数据，请确保 youtube/ 目录下有对应 CSV 文件")