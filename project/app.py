"""
YouTube 爆款预测 Web 服务

启动方式: python app.py
浏览器访问: http://localhost:5000

功能: 输入视频发布前元数据 -> 预测爆款概率
"""
import os

import pandas as pd
from flask import Flask, render_template, request, jsonify

from business_predictor import MODEL_PATH, VideoInput, predict_videos

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))


def model_ready_error():
    if not os.path.exists(MODEL_PATH):
        return f"未找到模型: {MODEL_PATH}，请先运行 python main.py 完成训练"
    return None


def parse_author_trending_count(value):
    """用户不知道频道历史热门次数时，填0按冷启动频道处理。"""
    try:
        count = float(value)
    except (TypeError, ValueError):
        count = 0.0
    return max(count, 0.0)


@app.route("/")
def index():
    error = model_ready_error()
    if error:
        return f"<h2>模型未就绪</h2><p>{error}</p>", 500
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    error = model_ready_error()
    if error:
        return jsonify({"error": error}), 500

    data = request.get_json() or {}
    publish_time = data.get("publish_time") or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    video = VideoInput(
        title=data.get("title", ""),
        description=data.get("description", ""),
        tags=data.get("tags", ""),
        publish_time=publish_time,
        category_name=data.get("category_name", "Entertainment"),
        country=str(data.get("country", "US")).upper(),
        author_name=data.get("author_name", "Demo Creator"),
        author_historical_trending_count=parse_author_trending_count(
            data.get("author_trending_count", 0)
        ),
    )

    try:
        result = predict_videos([video]).iloc[0]
    except Exception as exc:
        return jsonify({"error": f"预测失败: {exc}"}), 500

    tips = []
    title_len = len(str(video.title))
    tag_count = len([
        t.strip() for t in str(video.tags).replace("，", ",").split(",") if t.strip()
    ])
    if title_len < 15:
        tips.append("标题偏短，可补充核心卖点")
    elif title_len > 70:
        tips.append("标题偏长，建议压缩重点信息")
    if tag_count < 3:
        tips.append("标签较少，建议补充3-8个主题标签")
    pub_dt = pd.to_datetime(video.publish_time, errors="coerce")
    if pd.notna(pub_dt) and pub_dt.hour < 6:
        tips.append("发布时间偏凌晨，建议调整至黄金时段")

    prob = float(result["viral_probability"])
    return jsonify({
        "viral_probability": round(prob * 100, 1),
        "viral_probability_raw": round(prob, 4),
        "prediction": int(result["prediction"]),
        "risk_level": result["risk_level"],
        "business_suggestion": result["business_suggestion"],
        "tips": tips,
    })


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  YouTube 爆款预测系统")
    print("  浏览器打开: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host="0.0.0.0", port=5000)
