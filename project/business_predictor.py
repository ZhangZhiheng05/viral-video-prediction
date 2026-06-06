"""
业务级爆款潜力预测原型。

支持两种使用方式：
1. 单条演示: python business_predictor.py --demo
2. 批量预测: python business_predictor.py --input input_samples.csv --output output/business_predictions.csv

输入为真实发布前元数据，而不是手工构造好的模型特征。
"""
import argparse
import os
import pickle
from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np
import pandas as pd

from feature_engineering.feature_engineering import (
    extract_text_features,
    extract_sentiment_features,
    extract_time_features,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_PATH = os.path.join(OUTPUT_DIR, "best_model.pkl")
FEATURE_PATH = os.path.join(OUTPUT_DIR, "features_labeled.csv")

COUNTRY_ORDER = ["RU", "MX", "FR", "CA", "DE", "KR", "IN", "JP", "US", "GB"]
CATEGORY_ORDER = [
    "Autos & Vehicles", "Comedy", "Education", "Entertainment", "Film & Animation",
    "Gaming", "Howto & Style", "Music", "News & Politics", "People & Blogs",
    "Pets & Animals", "Science & Technology", "Shows", "Sports", "Travel & Events",
]


@dataclass
class VideoInput:
    title: str
    description: str = ""
    tags: str = ""
    publish_time: str = "2026-06-04 20:00:00"
    category_name: str = "Entertainment"
    country: str = "US"
    author_name: str = "Demo Creator"
    author_historical_trending_count: float = 1.0


def load_model_bundle() -> Dict:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"未找到模型文件: {MODEL_PATH}，请先运行 python main.py")
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_feature_names() -> List[str]:
    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError(f"未找到特征文件: {FEATURE_PATH}，请先运行 python main.py")
    df = pd.read_csv(FEATURE_PATH, nrows=1)
    return [col for col in df.columns if col != "label"]


def normalize_input(row: Dict) -> VideoInput:
    def get(*names, default=""):
        for name in names:
            if name in row and not pd.isna(row[name]):
                return row[name]
        return default

    return VideoInput(
        title=str(get("title", default="")),
        description=str(get("description", default="")),
        tags=str(get("tags", "tag_names", default="")),
        publish_time=str(get("publish_time", "pubdate_str", default="2026-06-04 20:00:00")),
        category_name=str(get("category_name", "tname", default="Entertainment")),
        country=str(get("country", default="US")).upper(),
        author_name=str(get("author_name", "author", "channel_title", default="Demo Creator")),
        author_historical_trending_count=float(get("author_historical_trending_count", default=1) or 1),
    )


def build_feature_frame(videos: List[VideoInput], feature_names: List[str]) -> pd.DataFrame:
    raw = pd.DataFrame([asdict(v) for v in videos])
    raw["channel_title"] = raw["author_name"]

    text_features = extract_text_features(raw, title_col="title", desc_col="description", tags_col="tags")
    sentiment_features = extract_sentiment_features(raw, title_col="title", desc_col="description")
    time_features = extract_time_features(raw, time_col="publish_time")

    extra = pd.DataFrame(index=raw.index)

    # 业务预测阶段没有“全局热点词词表”，用标签/标题词数近似一个可解释的热词命中信号。
    tag_count = text_features.get("tag_count", pd.Series(0, index=raw.index))
    title_sentiment = sentiment_features.get("title_total_sentiment", pd.Series(0, index=raw.index))
    extra["trending_word_hits"] = (tag_count + title_sentiment).clip(upper=50)
    extra["trending_word_ratio"] = extra["trending_word_hits"] / 51.0
    extra["has_trending_words"] = (extra["trending_word_hits"] > 0).astype(int)

    countries = raw["country"].fillna("US").astype(str).str.upper()
    country_map = {c: i for i, c in enumerate(COUNTRY_ORDER)}
    extra["country_encoded"] = countries.map(country_map).fillna(country_map.get("US", 8)).astype(int)
    for country in COUNTRY_ORDER:
        extra[f"country_{country}"] = (countries == country).astype(int)

    categories = raw["category_name"].fillna("Entertainment").astype(str)
    category_map = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    extra["category_encoded"] = categories.map(category_map).fillna(category_map["Entertainment"]).astype(int)

    author_counts = pd.to_numeric(raw["author_historical_trending_count"], errors="coerce").fillna(1).clip(lower=1)
    extra["author_name_len"] = raw["author_name"].fillna("").astype(str).apply(len)
    extra["author_influence"] = np.log1p(author_counts)
    extra["author_video_count"] = author_counts
    extra["author_is_top"] = (author_counts >= 10).astype(int)

    features = pd.concat([text_features, sentiment_features, extra, time_features], axis=1).fillna(0)
    aligned = pd.DataFrame(0.0, index=features.index, columns=feature_names)
    for col in feature_names:
        if col in features.columns:
            aligned[col] = features[col].astype(float)
    return aligned


def level_from_probability(prob: float) -> str:
    if prob >= 0.65:
        return "高潜力"
    if prob >= 0.40:
        return "中等潜力"
    return "低潜力"


def build_suggestions(video: VideoInput, feature_row: pd.Series, probability: float) -> str:
    suggestions = []
    title_len = feature_row.get("title_char_len", 0)
    tag_count = feature_row.get("tag_count", 0)
    author_count = video.author_historical_trending_count

    if title_len < 15:
        suggestions.append("标题偏短，可补充核心卖点")
    elif title_len > 70:
        suggestions.append("标题偏长，建议压缩重点信息")
    else:
        suggestions.append("标题长度较合理")

    if tag_count < 3:
        suggestions.append("标签较少，可补充3-8个主题标签")
    elif tag_count > 15:
        suggestions.append("标签较多，建议保留高相关标签")
    else:
        suggestions.append("标签数量适中")

    if feature_row.get("is_prime_time", 0) == 1:
        suggestions.append("发布时间处于黄金时段")
    else:
        suggestions.append("可考虑午间或晚间黄金时段发布")

    if author_count >= 10:
        suggestions.append("UP主历史热度较强，可提高冷启动权重")
    else:
        suggestions.append("UP主历史热度有限，建议强化标题与标签策略")

    if probability >= 0.65:
        suggestions.append("建议优先推荐与重点运营")
    elif probability >= 0.40:
        suggestions.append("建议进入候选池观察早期反馈")
    else:
        suggestions.append("建议普通发布，等待早期互动数据再决策")

    return "；".join(suggestions)


def predict_videos(videos: List[VideoInput]) -> pd.DataFrame:
    bundle = load_model_bundle()
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = bundle.get("feature_names") or load_feature_names()

    features = build_feature_frame(videos, feature_names)
    scaled = scaler.transform(features)
    probabilities = model.predict_proba(scaled)[:, 1]
    predictions = model.predict(scaled)

    rows = []
    for i, video in enumerate(videos):
        prob = float(probabilities[i])
        rows.append({
            **asdict(video),
            "viral_probability": round(prob, 4),
            "prediction": int(predictions[i]),
            "risk_level": level_from_probability(prob),
            "business_suggestion": build_suggestions(video, features.iloc[i], prob),
        })
    return pd.DataFrame(rows)


def demo_video() -> VideoInput:
    return VideoInput(
        title="Amazing AI Tools You Must Try in 2026!",
        description="A practical review of new AI tools for creators, students and developers.",
        tags="AI|technology|tutorial|productivity|tools|2026",
        publish_time="2026-06-04 20:30:00",
        category_name="Science & Technology",
        country="US",
        author_name="Future Tech Lab",
        author_historical_trending_count=15,
    )


def run_demo():
    result = predict_videos([demo_video()])
    row = result.iloc[0]
    print("=" * 70)
    print("业务级爆款潜力预测原型 - 单条预测")
    print("=" * 70)
    print(f"标题: {row['title']}")
    print(f"分类/国家: {row['category_name']} / {row['country']}")
    print(f"爆款潜力概率: {row['viral_probability']:.4f}")
    print(f"潜力等级: {row['risk_level']}")
    print(f"业务建议: {row['business_suggestion']}")


def run_batch(input_path: str, output_path: str):
    df = pd.read_csv(input_path)
    videos = [normalize_input(row) for row in df.to_dict(orient="records")]
    result = predict_videos(videos)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"批量预测完成: {output_path}")
    print(result[["title", "viral_probability", "risk_level"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="业务级爆款潜力预测原型")
    parser.add_argument("--demo", action="store_true", help="运行单条预测演示")
    parser.add_argument("--input", help="批量预测输入CSV")
    parser.add_argument("--output", default=os.path.join(OUTPUT_DIR, "business_predictions.csv"), help="批量预测输出CSV")
    args = parser.parse_args()

    if args.input:
        run_batch(args.input, args.output)
    else:
        run_demo()


if __name__ == "__main__":
    main()
