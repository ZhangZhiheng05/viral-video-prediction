"""
可视化模块
功能：
1. 数据分析图 (分类分布、播放量分布、时间热力图、词云、散点图)
2. 模型分析图 (ROC曲线、混淆矩阵、特征重要性、模型对比)
3. 趋势分析图 (热门视频时间趋势、B站预测结果图、跨平台对比)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm
import seaborn as sns
import os
import re
from sklearn.metrics import roc_curve
from collections import Counter


def get_chinese_font():
    font_candidates = [
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\simhei.ttf',
        r'C:\Windows\Fonts\simsun.ttc',
        r'C:\Windows\Fonts\Deng.ttf'
    ]
    for font_path in font_candidates:
        if os.path.exists(font_path):
            fm.fontManager.addfont(font_path)
            return fm.FontProperties(fname=font_path).get_name(), font_path
    return 'DejaVu Sans', None

CHINESE_FONT_NAME, CHINESE_FONT_PATH = get_chinese_font()

# 设置中文字体
plt.rcParams['font.sans-serif'] = [CHINESE_FONT_NAME, 'Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 180
plt.rcParams['savefig.dpi'] = 180
plt.rcParams['savefig.bbox'] = 'tight'


def set_style():
    """统一设置图表风格"""
    sns.set_theme(style="whitegrid", font=CHINESE_FONT_NAME)
    plt.rcParams['font.sans-serif'] = [CHINESE_FONT_NAME, 'Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False


def get_output_dir():
    """获取output目录"""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base, "output", "figures")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# ==========================================
# 数据分析图
# ==========================================

def plot_category_distribution(df, cat_col='category_name', top_n=15, source='YouTube'):
    """视频分类分布图"""
    set_style()
    if cat_col not in df.columns:
        print(f"警告: 未找到分类列 '{cat_col}'")
        return

    cat_counts = df[cat_col].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("viridis", len(cat_counts))
    bars = ax.barh(range(len(cat_counts)), cat_counts.values, color=colors)
    ax.set_yticks(range(len(cat_counts)))
    ax.set_yticklabels(cat_counts.index, fontsize=9)
    ax.set_xlabel('视频数量', fontsize=12)
    ax.set_title(f'{source} 视频分类分布 (Top {top_n})', fontsize=14, fontweight='bold')
    ax.invert_yaxis()

    for i, (bar, val) in enumerate(zip(bars, cat_counts.values)):
        ax.text(val + max(cat_counts.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:,}', va='center', fontsize=8)

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'category_distribution.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_views_distribution(df, views_col='views', source='YouTube'):
    """播放量分布图 (对数尺度)"""
    set_style()
    if views_col not in df.columns:
        return

    views = df[views_col].dropna()
    views = views[views > 0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 直方图
    axes[0].hist(np.log10(views), bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    axes[0].set_xlabel('播放量 (log10)', fontsize=11)
    axes[0].set_ylabel('视频数量', fontsize=11)
    axes[0].set_title(f'{source} 播放量分布 (对数尺度)', fontsize=13, fontweight='bold')
    axes[0].axvline(np.log10(views.median()), color='red', linestyle='--',
                    label=f'中位数: {views.median():,.0f}')
    axes[0].axvline(np.log10(views.mean()), color='orange', linestyle='--',
                    label=f'平均数: {views.mean():,.0f}')
    axes[0].legend(fontsize=8)

    # 箱线图
    axes[1].boxplot(np.log10(views), vert=True, patch_artist=True,
                    boxprops=dict(facecolor='lightblue'),
                    medianprops=dict(color='red'))
    axes[1].set_ylabel('播放量 (log10)', fontsize=11)
    axes[1].set_title(f'{source} 播放量箱线图', fontsize=13, fontweight='bold')

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'views_distribution.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_publish_time_heatmap(df, time_col='publish_time', source='YouTube'):
    """发布时间热力图 (星期几 x 小时)"""
    set_style()
    if time_col not in df.columns:
        return

    time_series = pd.to_datetime(df[time_col], errors='coerce')
    df_temp = pd.DataFrame({
        'hour': time_series.dt.hour,
        'dayofweek': time_series.dt.dayofweek
    }).dropna()

    heatmap_data = df_temp.groupby(['dayofweek', 'hour']).size().unstack(fill_value=0)

    day_labels = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(heatmap_data, cmap='YlOrRd', annot=True, fmt='d',
                linewidths=0.5, cbar_kws={'label': '视频数量'},
                xticklabels=range(24),
                yticklabels=[day_labels[i] for i in heatmap_data.index if i < 7],
                ax=ax)
    ax.set_xlabel('发布时间 (小时)', fontsize=12)
    ax.set_ylabel('星期', fontsize=12)
    ax.set_title(f'{source} 发布时间热力图 (星期×小时)', fontsize=14, fontweight='bold')

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'publish_time_heatmap.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_title_characteristics(df, label_col='label', source='YouTube'):
    """标题特征与爆款率分析图 - 发布前特征分析"""
    set_style()
    if label_col not in df.columns or 'title' not in df.columns:
        return

    titles = df['title'].fillna('')
    label = df[label_col]

    # 按标题长度分组
    df_plot = pd.DataFrame({
        'title_len': titles.apply(len),
        'label': label
    })

    # 分组统计
    bins = pd.cut(df_plot['title_len'],
                  bins=[0, 20, 40, 60, 80, 100, 200, float('inf')],
                  labels=['0-20', '20-40', '40-60', '60-80', '80-100', '100-200', '200+'])
    df_plot['len_group'] = bins

    group_stats = df_plot.groupby('len_group').agg(
        视频数量=('label', 'count'),
        爆款率=('label', 'mean')
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(12, 5))

    bars = ax1.bar(range(len(group_stats)), group_stats['视频数量'].values,
                   color='steelblue', alpha=0.7)
    ax1.set_xlabel('标题长度 (字符数)', fontsize=12)
    ax1.set_ylabel('视频数量', fontsize=12, color='steelblue')
    ax1.set_xticks(range(len(group_stats)))
    ax1.set_xticklabels(group_stats['len_group'].values)

    ax2 = ax1.twinx()
    ax2.plot(range(len(group_stats)), group_stats['爆款率'].values * 100,
             'r-o', linewidth=2, markersize=8, color='coral')
    ax2.set_ylabel('爆款率 (%)', fontsize=12, color='coral')
    ax2.tick_params(axis='y', labelcolor='coral')

    for i, row in group_stats.iterrows():
        ax2.text(i, row['爆款率'] * 100 + 0.5, f"{row['爆款率']*100:.1f}%",
                 ha='center', fontsize=9, fontweight='bold')

    ax1.set_title(f'{source} 标题长度与爆款率关系 (发布前特征)', fontsize=14, fontweight='bold')

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'title_length_vs_viral.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_tag_count_vs_viral(df, tags_col='tags', label_col='label', source='YouTube'):
    """标签数量与爆款率分析"""
    set_style()
    if label_col not in df.columns:
        return

    def count_tags(tag_str):
        if pd.isna(tag_str) or str(tag_str).strip() == '':
            return 0
        tag_str = str(tag_str)
        if '|' in tag_str:
            return len([t for t in tag_str.split('|') if t.strip()])
        if ',' in tag_str:
            return len([t for t in tag_str.split(',') if t.strip()])
        return 1

    tag_counts = df[tags_col].apply(count_tags)
    label = df[label_col]

    df_plot = pd.DataFrame({'tag_count': tag_counts, 'label': label})
    df_plot['tag_count'] = df_plot['tag_count'].clip(upper=30)

    group_stats = df_plot.groupby('tag_count').agg(
        视频数量=('label', 'count'),
        爆款率=('label', 'mean')
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.bar(group_stats['tag_count'], group_stats['视频数量'],
            color='lightgreen', alpha=0.7, edgecolor='white')
    ax1.set_xlabel('标签数量', fontsize=12)
    ax1.set_ylabel('视频数量', fontsize=12, color='green')

    ax2 = ax1.twinx()
    ax2.plot(group_stats['tag_count'], group_stats['爆款率'] * 100,
             'b-o', linewidth=2, markersize=6)
    ax2.set_ylabel('爆款率 (%)', fontsize=12, color='blue')
    ax2.tick_params(axis='y', labelcolor='blue')

    ax1.set_title(f'{source} 标签数量与爆款率关系 (发布前特征)', fontsize=14, fontweight='bold')

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'tag_count_vs_viral.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_category_viral_rate(df, cat_col='category_name', label_col='label',
                              source='YouTube', top_n=15):
    """不同分类的爆款概率分析"""
    set_style()
    if cat_col not in df.columns or label_col not in df.columns:
        return

    cat_stats = df.groupby(cat_col).agg(
        视频总数=('video_id', 'count') if 'video_id' in df.columns else (label_col, 'count'),
        爆款率=(label_col, 'mean')
    ).reset_index()

    cat_stats = cat_stats[cat_stats['视频总数'] >= 50]  # 过滤样本太少的分类
    cat_stats = cat_stats.sort_values('爆款率', ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.RdYlGn(cat_stats['爆款率'].values)

    bars = ax.barh(range(len(cat_stats)), cat_stats['爆款率'].values * 100, color=colors)
    ax.set_yticks(range(len(cat_stats)))
    ax.set_yticklabels(cat_stats[cat_col].values, fontsize=9)
    ax.set_xlabel('爆款率 (%)', fontsize=12)
    ax.set_title(f'{source} 各分类爆款率分析 (发布前特征)', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.axvline(20, color='red', linestyle='--', linewidth=1, alpha=0.7,
               label='基准线 20%')

    for bar, rate, count in zip(bars, cat_stats['爆款率'].values, cat_stats['视频总数'].values):
        ax.text(rate * 100 + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{rate*100:.1f}% (n={count})', va='center', fontsize=8)

    ax.legend(fontsize=9)
    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'category_viral_rate.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_author_vs_viral(df, label_col='label', source='YouTube'):
    """UP主特征与爆款潜力分析 - 发布前特征"""
    set_style()
    if label_col not in df.columns:
        return

    label = df[label_col]
    source_key = str(source).lower()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 子图1: 作者名长度 vs 爆款率
    if 'author' in df.columns:
        author_col = 'author'
    elif 'channel_title' in df.columns:
        author_col = 'channel_title'
    else:
        plt.close(fig)
        return

    author_lens = df[author_col].fillna('').apply(len)
    bins = pd.cut(author_lens, bins=[0, 5, 10, 15, 20, 30, 50, float('inf')],
                  labels=['0-5', '5-10', '10-15', '15-20', '20-30', '30-50', '50+'])
    df_al = pd.DataFrame({'len_group': bins, 'label': label})
    al_stats = df_al.groupby('len_group').agg(爆款率=('label', 'mean')).reset_index()
    bars = axes[0].bar(range(len(al_stats)), al_stats['爆款率'].values * 100,
                       color='steelblue', edgecolor='white')
    axes[0].set_xticks(range(len(al_stats)))
    axes[0].set_xticklabels(al_stats['len_group'].values, rotation=45)
    axes[0].set_xlabel('UP主名长度 (字符)', fontsize=10)
    axes[0].set_ylabel('爆款率 (%)', fontsize=10)
    axes[0].set_title('UP主名长度 vs 爆款率', fontsize=12, fontweight='bold')
    for i, row in al_stats.iterrows():
        axes[0].text(i, row['爆款率'] * 100 + 0.5, f"{row['爆款率']*100:.1f}%",
                     ha='center', fontsize=8)

    # 子图2: 作者影响力 vs 爆款率
    if source_key == 'bilibili' and 'author_fans' in df.columns:
        fans = pd.to_numeric(df['author_fans'], errors='coerce').fillna(0)
        fans_bins = pd.cut(fans, bins=[0, 100, 1000, 10000, 100000, 1000000, float('inf')],
                           labels=['0-100', '100-1K', '1K-1W', '1W-10W', '10W-100W', '100W+'])
        df_fb = pd.DataFrame({'fans_group': fans_bins, 'label': label})
        fb_stats = df_fb.groupby('fans_group').agg(爆款率=('label', 'mean')).reset_index()
        axes[1].bar(range(len(fb_stats)), fb_stats['爆款率'].values * 100,
                    color='coral', edgecolor='white')
        axes[1].set_xticks(range(len(fb_stats)))
        axes[1].set_xticklabels(fb_stats['fans_group'].values, rotation=45)
        axes[1].set_xlabel('UP主粉丝数', fontsize=10)
        axes[1].set_ylabel('爆款率 (%)', fontsize=10)
        axes[1].set_title('粉丝数 vs 爆款率', fontsize=12, fontweight='bold')
        for i, row in fb_stats.iterrows():
            axes[1].text(i, row['爆款率'] * 100 + 0.5, f"{row['爆款率']*100:.1f}%",
                         ha='center', fontsize=8)
    elif source_key == 'youtube' and 'channel_title' in df.columns:
        channel_counts = df[author_col].value_counts()
        trending = df[author_col].map(channel_counts)
        trending_bins = pd.cut(trending, bins=[0, 1, 2, 5, 10, 20, 50, float('inf')],
                               labels=['1', '2', '3-5', '6-10', '11-20', '21-50', '50+'])
        df_tc = pd.DataFrame({'tc_group': trending_bins, 'label': label})
        tc_stats = df_tc.groupby('tc_group').agg(爆款率=('label', 'mean')).reset_index()
        axes[1].bar(range(len(tc_stats)), tc_stats['爆款率'].values * 100,
                    color='coral', edgecolor='white')
        axes[1].set_xticks(range(len(tc_stats)))
        axes[1].set_xticklabels(tc_stats['tc_group'].values, rotation=45)
        axes[1].set_xlabel('频道上热门次数', fontsize=10)
        axes[1].set_ylabel('爆款率 (%)', fontsize=10)
        axes[1].set_title('频道热门频次 vs 爆款率', fontsize=12, fontweight='bold')
        for i, row in tc_stats.iterrows():
            axes[1].text(i, row['爆款率'] * 100 + 0.5, f"{row['爆款率']*100:.1f}%",
                         ha='center', fontsize=8)

    # 子图3: 头部UP主 vs 普通UP主爆款率对比
    if source_key == 'bilibili' and 'author_fans' in df.columns:
        fans = pd.to_numeric(df['author_fans'], errors='coerce').fillna(0)
        is_top = (fans >= fans.quantile(0.90)).astype(int)
    elif source_key == 'youtube' and 'channel_title' in df.columns:
        channel_counts = df[author_col].value_counts()
        trending = df[author_col].map(channel_counts)
        is_top = (trending >= trending.quantile(0.90)).astype(int)
    else:
        is_top = pd.Series(0, index=df.index)

    top_viral = label[is_top == 1].mean() * 100
    normal_viral = label[is_top == 0].mean() * 100
    axes[2].bar(['普通UP主', '头部UP主 (前10%)'], [normal_viral, top_viral],
                color=['skyblue', 'gold'], edgecolor='white', width=0.5)
    axes[2].set_ylabel('爆款率 (%)', fontsize=10)
    axes[2].set_title('头部 vs 普通UP主爆款率', fontsize=12, fontweight='bold')
    for i, v in enumerate([normal_viral, top_viral]):
        axes[2].text(i, v + 0.5, f"{v:.1f}%", ha='center', fontsize=11, fontweight='bold')

    fig.suptitle(f'{source} UP主特征与爆款潜力关系分析 (发布前特征)',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'author_vs_viral.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_sentiment_vs_viral(df, label_col='label', source='YouTube'):
    """文本情感与爆款率分析 (使用标题和描述文本)"""
    set_style()
    if label_col not in df.columns or 'title' not in df.columns:
        return

    label = df[label_col]
    titles = df['title'].fillna('')

    # 使用简易情感分析
    POS = set(["精彩", "绝了", "太强", "无敌", "神作", "爆笑", "超神",
               "好看", "收藏", "推荐", "三连", "必看", "震撼", "惊艳",
               "牛逼", "最强", "完美", "良心", "赞", "爱了", "赢了",
               "疯狂", "燃", "炸裂", "封神", "离谱", "天秀",
               "amazing", "best", "awesome", "love", "great", "excellent", "wow",
               "incredible", "fantastic", "perfect", "beautiful", "epic",
               "must watch", "hilarious", "insane", "genius", "new"])
    NEG = set(["失望", "垃圾", "无聊", "烂", "差", "恶心", "无语",
               "尴尬", "难看", "不行", "翻车", "避雷",
               "bad", "terrible", "awful", "boring", "hate", "worst"])

    def get_sentiment(text):
        text_lower = str(text).lower()
        pos = sum(1 for w in POS if w.lower() in text_lower)
        neg = sum(1 for w in NEG if w.lower() in text_lower)
        total = pos + neg
        if total == 0:
            return '无情感词', 0
        polarity = (pos - neg) / (total + 1)
        if polarity > 0:
            return '积极', polarity
        elif polarity < 0:
            return '消极', polarity
        else:
            return '中性', 0

    sent_results = titles.apply(get_sentiment)
    sent_labels = sent_results.apply(lambda x: x[0])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 各情感类别分布
    sent_counts = sent_labels.value_counts()
    colors_map = {'积极': 'green', '消极': 'red', '中性': 'gray', '无情感词': 'lightgray'}
    bar_colors = [colors_map.get(k, 'lightgray') for k in sent_counts.index]
    axes[0].bar(sent_counts.index, sent_counts.values, color=bar_colors, edgecolor='white')
    axes[0].set_xlabel('标题情感倾向', fontsize=11)
    axes[0].set_ylabel('视频数量', fontsize=11)
    axes[0].set_title('标题情感分布', fontsize=12, fontweight='bold')
    for i, v in enumerate(sent_counts.values):
        axes[0].text(i, v + max(sent_counts.values) * 0.01, str(v), ha='center', fontsize=9)

    # 各情感类别爆款率
    df_sent = pd.DataFrame({'sent': sent_labels, 'label': label})
    sent_viral = df_sent.groupby('sent').agg(
        爆款率=('label', 'mean'),
        数量=('label', 'count')
    ).reindex(['积极', '中性', '消极', '无情感词']).fillna(0)

    bar_colors2 = [colors_map.get(k, 'lightgray') for k in sent_viral.index]
    axes[1].bar(sent_viral.index, sent_viral['爆款率'].values * 100,
                color=bar_colors2, edgecolor='white')
    axes[1].set_xlabel('标题情感倾向', fontsize=11)
    axes[1].set_ylabel('爆款率 (%)', fontsize=11)
    axes[1].set_title('标题情感 vs 爆款率', fontsize=12, fontweight='bold')
    axes[1].axhline(20, color='red', linestyle='--', linewidth=1, alpha=0.7,
                    label='基准线 20%')
    axes[1].legend(fontsize=8)
    for i, row in sent_viral.iterrows():
        axes[1].text(i, row['爆款率'] * 100 + 0.5,
                     f"{row['爆款率']*100:.1f}% (n={int(row['数量'])})",
                     ha='center', fontsize=9)

    fig.suptitle(f'{source} 标题情感与爆款率关系 (发布前特征)',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'sentiment_vs_viral.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_hourly_publish_pattern(df, time_col='publish_time', source='YouTube'):
    """发布小时分布图"""
    set_style()
    if time_col not in df.columns:
        return

    time_series = pd.to_datetime(df[time_col], errors='coerce').dropna()
    hours = time_series.dt.hour

    fig, ax = plt.subplots(figsize=(10, 5))
    hour_counts = hours.value_counts().sort_index()
    ax.bar(hour_counts.index, hour_counts.values, color='steelblue', edgecolor='white')
    ax.set_xlabel('发布时间 (小时)', fontsize=12)
    ax.set_ylabel('视频数量', fontsize=12)
    ax.set_title(f'{source} 发布时间分布 (按小时)', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24, 2))

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'hourly_publish_pattern.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_wordcloud(df, text_col='title', source='YouTube', max_words=200):
    """词云图"""
    try:
        from wordcloud import WordCloud
    except ImportError:
        print("wordcloud 未安装，跳过词云生成")
        return

    set_style()
    text = ' '.join(df[text_col].fillna('').astype(str).tolist())

    # 基础英文停用词
    stopwords = set(['the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on',
                     'at', 'to', 'for', 'of', 'and', 'or', 'it', 'that', 'this',
                     'with', 'from', 'by', 'as', 'be', 'has', 'have', 'had',
                     'not', 'but', 'all', 'can', 'will', 'just', 'so', 'if',
                     'we', 'you', 'he', 'she', 'they', 'i', 'me', 'my', 'your',
                     'his', 'her', 'its', 'our', 'their', 'no', 'yes', 'up',
                     'out', 'about', 'get', 'do', 'don', 'does', 'did', 'one',
                     'two', 'new', 'more', 'now', 'some', 'what', 'which', 'who',
                     'how', 'when', 'where', 'why', 'very', 'too', 'also',
                     'feat', 'official', 'video', 'music', 'ft', 'hd', '1080p',
                     '2026', '2025', '2024', '2023', '2022', '2021', '2020'])

    wc = WordCloud(width=1200, height=600, background_color='white',
                   max_words=max_words, stopwords=stopwords,
                   font_path=CHINESE_FONT_PATH,
                   colormap='viridis', contour_width=1, contour_color='steelblue')

    wc.generate(text)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'{source} 热门视频标题词云', fontsize=16, fontweight='bold')

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'wordcloud.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_weekday_vs_viral(df, time_col='publish_time', label_col='label', source='YouTube'):
    """不同星期发布视频的爆款率"""
    set_style()
    if time_col not in df.columns or label_col not in df.columns:
        return

    time_series = pd.to_datetime(df[time_col], errors='coerce')
    df_temp = pd.DataFrame({
        'dayofweek': time_series.dt.dayofweek,
        'label': df[label_col]
    }).dropna()

    day_labels = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    viral_rate = df_temp.groupby('dayofweek')['label'].mean() * 100
    count = df_temp.groupby('dayofweek').size()

    fig, ax1 = plt.subplots(figsize=(10, 5))
    days = [day_labels[i] for i in viral_rate.index if i < 7]
    ax1.bar(range(len(days)), viral_rate.values[:len(days)],
            color='coral', edgecolor='white')
    ax1.set_ylabel('爆款率 (%)', fontsize=12, color='coral')
    ax1.tick_params(axis='y', labelcolor='coral')
    ax1.set_xticks(range(len(days)))
    ax1.set_xticklabels(days)

    ax2 = ax1.twinx()
    ax2.plot(range(len(days)), count.values[:len(days)],
             'b-o', linewidth=2, markersize=8)
    ax2.set_ylabel('视频数量', fontsize=12, color='blue')
    ax2.tick_params(axis='y', labelcolor='blue')

    ax1.set_title(f'{source} 不同星期发布视频的爆款率', fontsize=14, fontweight='bold')

    for i, (rate, cnt) in enumerate(zip(viral_rate.values[:len(days)], count.values[:len(days)])):
        ax1.text(i, rate + 0.5, f'{rate:.1f}%', ha='center', fontsize=9, fontweight='bold')

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'weekday_vs_viral.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


# ==========================================
# 模型分析图
# ==========================================

def plot_roc_curves(model_metrics_list):
    """ROC曲线对比图"""
    set_style()
    fig, ax = plt.subplots(figsize=(8, 7))

    colors = ['steelblue', 'coral', 'green']
    for i, metrics in enumerate(model_metrics_list):
        if metrics is None:
            continue
        fpr, tpr, _ = roc_curve(metrics['真实标签'], metrics['预测概率'])
        auc = metrics['ROC-AUC']
        ax.plot(fpr, tpr, linewidth=2, color=colors[i % len(colors)],
                label=f"{metrics['模型名称']} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='随机猜测')
    ax.set_xlabel('假正率 (False Positive Rate)', fontsize=12)
    ax.set_ylabel('真正率 (True Positive Rate)', fontsize=12)
    ax.set_title('ROC 曲线对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'roc_curves.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_confusion_matrix(metrics, model_name="Model"):
    """混淆矩阵图"""
    set_style()
    cm = metrics['混淆矩阵']

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['非爆款', '爆款'],
                yticklabels=['非爆款', '爆款'],
                cbar_kws={'label': '数量'}, ax=ax)
    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title(f'{model_name} 混淆矩阵', fontsize=14, fontweight='bold')

    fig.tight_layout()
    safe_name = model_name.replace(' ', '_').replace('(', '').replace(')', '')
    save_path = os.path.join(get_output_dir(), f'confusion_matrix_{safe_name}.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_feature_importance(metrics, model_name="Model", top_n=20):
    """特征重要性图"""
    set_style()
    if '特征重要性' not in metrics:
        print(f"{model_name} 无特征重要性数据")
        return

    fi = metrics['特征重要性'].head(top_n)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = sns.color_palette("viridis", len(fi))
    bars = ax.barh(range(len(fi)), fi['importance'].values, color=colors)
    ax.set_yticks(range(len(fi)))
    ax.set_yticklabels(fi['feature'].values, fontsize=9)
    ax.set_xlabel('重要性', fontsize=12)
    ax.set_title(f'{model_name} 特征重要性 (Top {top_n})', fontsize=14, fontweight='bold')
    ax.invert_yaxis()

    for bar, val in zip(bars, fi['importance'].values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=8)

    fig.tight_layout()
    safe_name = model_name.replace(' ', '_').replace('(', '').replace(')', '')
    save_path = os.path.join(get_output_dir(), f'feature_importance_{safe_name}.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_model_comparison(comparison_df):
    """模型效果对比图"""
    set_style()
    metrics_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics_cols))
    width = 0.25

    for i, (model_name, row) in enumerate(comparison_df.iterrows()):
        values = [row[col] for col in metrics_cols]
        bars = ax.bar(x + i * width, values, width, label=model_name, alpha=0.85)

    ax.set_ylabel('分数', fontsize=12)
    ax.set_title('模型效果对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_cols, fontsize=10)
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'model_comparison.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


# ==========================================
# 趋势分析图
# ==========================================

def plot_trending_over_time(df, date_col='trending_date_dt', source='YouTube'):
    """热门视频时间趋势图"""
    set_style()
    if date_col not in df.columns:
        return

    dates = pd.to_datetime(df[date_col], errors='coerce').dropna()
    date_counts = dates.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(date_counts.index, date_counts.values,
            color='steelblue', linewidth=1.5, alpha=0.8)
    ax.fill_between(date_counts.index, date_counts.values,
                    alpha=0.2, color='steelblue')
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('热门视频数量', fontsize=12)
    ax.set_title(f'{source} 热门视频每日数量趋势', fontsize=14, fontweight='bold')
    fig.autofmt_xdate()

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'trending_over_time.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_bilibili_prediction_results(bilibili_metrics):
    """B站验证结果可视化"""
    set_style()
    if bilibili_metrics is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 混淆矩阵
    cm = bilibili_metrics['混淆矩阵']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['预测非爆款', '预测爆款'],
                yticklabels=['实际非爆款', '实际爆款'],
                cbar_kws={'label': '数量'}, ax=axes[0])
    axes[0].set_title('B站数据验证 - 混淆矩阵', fontsize=13, fontweight='bold')

    # 预测概率分布
    y_prob = bilibili_metrics['预测概率']
    y_true = bilibili_metrics['真实标签']

    viral_probs = y_prob[y_true == 1]
    non_viral_probs = y_prob[y_true == 0]

    axes[1].hist(non_viral_probs, bins=30, alpha=0.6, label='实际非爆款',
                 color='steelblue', edgecolor='white')
    axes[1].hist(viral_probs, bins=30, alpha=0.6, label='实际爆款',
                 color='coral', edgecolor='white')
    axes[1].axvline(0.5, color='red', linestyle='--', linewidth=1.5,
                    label='决策阈值 (0.5)')
    axes[1].set_xlabel('预测为爆款的概率', fontsize=11)
    axes[1].set_ylabel('视频数量', fontsize=11)
    axes[1].set_title('B站数据 - 预测概率分布', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'bilibili_validation.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_cross_platform_comparison(youtube_metrics, bilibili_metrics):
    """YouTube训练 vs B站验证 效果对比图"""
    set_style()  # Removed duplicate space
    if bilibili_metrics is None:
        return

    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    yt_values = [youtube_metrics[m] for m in [
        '准确率 (Accuracy)', '精确率 (Precision)', '召回率 (Recall)',
        'F1分数 (F1-Score)', 'ROC-AUC']]
    bl_values = [bilibili_metrics[m] for m in [
        '准确率 (Accuracy)', '精确率 (Precision)', '召回率 (Recall)',
        'F1分数 (F1-Score)', 'ROC-AUC']]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics_names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, yt_values, width, label='YouTube 测试集',
                   color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width / 2, bl_values, width, label='B站 验证集',
                   color='coral', alpha=0.85)

    ax.set_ylabel('分数', fontsize=12)
    ax.set_title('跨平台模型泛化能力对比 (YouTube → B站)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=11)
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars1, yt_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=8)
    for bar, val in zip(bars2, bl_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=8)

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'cross_platform_comparison.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def plot_category_viral_rate(df, cat_col='category_name', label_col='label',
                             min_count=30, source='YouTube'):
    """不同分类的爆款概率分析"""
    set_style()
    if cat_col not in df.columns or label_col not in df.columns:
        return

    cat_stats = df.groupby(cat_col).agg(
        count=(label_col, 'count'),
        viral_rate=(label_col, 'mean')
    ).query(f'count >= {min_count}').sort_values('viral_rate', ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("RdYlGn", len(cat_stats))
    bars = ax.barh(range(len(cat_stats)), cat_stats['viral_rate'].values * 100,
                   color=colors)
    ax.set_yticks(range(len(cat_stats)))
    ax.set_yticklabels(cat_stats.index, fontsize=9)
    ax.set_xlabel('爆款率 (%)', fontsize=12)
    ax.set_title(f'{source} 各分类爆款概率 (视频数≥{min_count})', fontsize=14, fontweight='bold')
    ax.invert_yaxis()

    for bar, rate, cnt in zip(bars, cat_stats['viral_rate'].values,
                              cat_stats['count'].values):
        ax.text(rate * 100 + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{rate*100:.1f}% (n={cnt:,})', va='center', fontsize=8)

    fig.tight_layout()
    save_path = os.path.join(get_output_dir(), 'category_viral_rate.png')
    fig.savefig(save_path)
    plt.close(fig)
    print(f"已保存: {save_path}")


def generate_all_plots(df_yt, df_bl=None, model_results=None,
                       bilibili_metrics=None):
    """
    一键生成所有图表
    参数:
        df_yt: YouTube 清洗后数据
        df_bl: B站清洗后数据
        model_results: 模型训练结果字典
        bilibili_metrics: B站验证指标
    """
    print("\n" + "=" * 60)
    print("开始生成可视化图表")
    print("=" * 60)

    out_dir = get_output_dir()
    print(f"输出目录: {out_dir}\n")

    # === 数据分析图 ===
    print("[数据分析图]")
    plot_category_distribution(df_yt, source='YouTube')
    plot_views_distribution(df_yt, source='YouTube')
    plot_publish_time_heatmap(df_yt, source='YouTube')
    plot_hourly_publish_pattern(df_yt, source='YouTube')

    try:
        plot_wordcloud(df_yt, source='YouTube')
    except Exception as e:
        print(f"词云生成失败: {e}")

    # 如果有标签列，绘制发布前特征分析图
    has_label = 'label' in df_yt.columns if isinstance(df_yt, pd.DataFrame) else False
    if has_label:
        plot_weekday_vs_viral(df_yt, source='YouTube')
        plot_category_viral_rate(df_yt, source='YouTube')
        print("\n[发布前特征与爆款率分析]")
        try:
            plot_title_characteristics(df_yt, source='YouTube')
        except Exception as e:
            print(f"标题特征图生成失败: {e}")
        try:
            plot_tag_count_vs_viral(df_yt, source='YouTube')
        except Exception as e:
            print(f"标签数量图生成失败: {e}")
        try:
            plot_author_vs_viral(df_yt, source='YouTube')
        except Exception as e:
            print(f"作者特征图生成失败: {e}")
        try:
            plot_sentiment_vs_viral(df_yt, source='YouTube')
        except Exception as e:
            print(f"情感分析图生成失败: {e}")

    # B站图表
    if df_bl is not None and len(df_bl) > 0:
        print("\n[B站数据分析图]")
        plot_category_distribution(df_bl, source='B站')
        plot_views_distribution(df_bl, source='B站')
        if 'publish_time' in df_bl.columns:
            plot_publish_time_heatmap(df_bl, source='B站')
            plot_hourly_publish_pattern(df_bl, source='B站')

    # === 模型分析图 ===
    if model_results is not None:
        print("\n[模型分析图]")
        all_metrics = model_results.get('all_metrics', [])
        comparison = model_results.get('comparison')

        if all_metrics:
            plot_roc_curves(all_metrics)

            for m in all_metrics:
                if m is not None:
                    plot_confusion_matrix(m, m['模型名称'])
                    if '特征重要性' in m:
                        plot_feature_importance(m, m['模型名称'])

        if comparison is not None:
            plot_model_comparison(comparison)

    # === 趋势分析图 ===
    if bilibili_metrics is not None:
        print("\n[趋势分析图]")
        plot_bilibili_prediction_results(bilibili_metrics)

        # 找到对应的 YouTube 模型指标做对比
        if all_metrics:
            yt_test_metrics = all_metrics[0]  # 第一个模型的YouTube测试结果
            plot_cross_platform_comparison(yt_test_metrics, bilibili_metrics)

    # 时间趋势
    if 'trending_date_dt' in df_yt.columns:
        plot_trending_over_time(df_yt, source='YouTube')

    print(f"\n所有图表已保存至: {out_dir}")
    print(f"共计生成文件数量: {len(os.listdir(out_dir))}")


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")

    yt_path = os.path.join(OUTPUT_DIR, "youtube_processed.csv")
    bl_path = os.path.join(OUTPUT_DIR, "bilibili_processed.csv")
    features_path = os.path.join(OUTPUT_DIR, "features_labeled.csv")

    df_yt = pd.read_csv(yt_path) if os.path.exists(yt_path) else pd.DataFrame()
    df_bl = pd.read_csv(bl_path) if os.path.exists(bl_path) else None

    if os.path.exists(features_path):
        df_f = pd.read_csv(features_path)
        if 'label' in df_f.columns:
            df_yt['label'] = df_f['label'].values

    generate_all_plots(df_yt, df_bl)