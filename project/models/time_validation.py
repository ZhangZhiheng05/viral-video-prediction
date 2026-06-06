"""
时间切分验证：更接近真实业务的“用历史预测未来”。

运行方式：python models/time_validation.py
输出：output/time_split_validation.txt
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')


def run_time_split_validation(train_ratio=0.8):
    yt_path = os.path.join(OUTPUT_DIR, 'youtube_processed.csv')
    feature_path = os.path.join(OUTPUT_DIR, 'features_labeled.csv')
    if not os.path.exists(yt_path) or not os.path.exists(feature_path):
        raise FileNotFoundError('请先运行 python main.py 生成 youtube_processed.csv 和 features_labeled.csv')

    yt = pd.read_csv(yt_path, usecols=['publish_time'])
    features = pd.read_csv(feature_path)
    if len(yt) != len(features):
        min_len = min(len(yt), len(features))
        yt = yt.iloc[:min_len].copy()
        features = features.iloc[:min_len].copy()

    data = features.copy()
    data['publish_time'] = pd.to_datetime(yt['publish_time'], errors='coerce')
    data = data.dropna(subset=['publish_time']).sort_values('publish_time').reset_index(drop=True)

    split_idx = int(len(data) * train_ratio)
    train = data.iloc[:split_idx]
    test = data.iloc[split_idx:]

    y_train = train['label']
    y_test = test['label']
    X_train = train.drop(columns=['label', 'publish_time'])
    X_test = test.drop(columns=['label', 'publish_time'])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_prob),
    }

    lines = []
    lines.append('时间切分验证报告')
    lines.append('=' * 60)
    lines.append('验证目的: 更接近真实业务中的“用历史视频预测未来视频”。')
    lines.append(f'总样本数: {len(data):,}')
    lines.append(f'训练集: {len(train):,} 条 ({train["publish_time"].min()} ~ {train["publish_time"].max()})')
    lines.append(f'测试集: {len(test):,} 条 ({test["publish_time"].min()} ~ {test["publish_time"].max()})')
    lines.append(f'训练集爆款比例: {y_train.mean():.2%}')
    lines.append(f'测试集爆款比例: {y_test.mean():.2%}')
    lines.append('')
    for k, v in metrics.items():
        lines.append(f'{k}: {v:.4f}')
    lines.append('')
    lines.append(f'混淆矩阵: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}')
    lines.append('')
    lines.append('说明: 时间切分通常比随机划分更严格，指标更能反映业务落地时的泛化能力。')

    report_path = os.path.join(OUTPUT_DIR, 'time_split_validation.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print('\n'.join(lines))
    print(f'\n报告已保存: {report_path}')
    return metrics


if __name__ == '__main__':
    run_time_split_validation()
