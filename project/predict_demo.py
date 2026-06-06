"""
爆款潜力预测演示入口。

该脚本现在调用 business_predictor.py，使用真实风格的视频发布前元数据
（标题、描述、标签、发布时间、分类、国家、UP主历史表现）输出爆款潜力概率。
"""
from business_predictor import run_demo


if __name__ == "__main__":
    run_demo()
