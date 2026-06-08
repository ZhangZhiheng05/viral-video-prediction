"""
B站时间序列验证：用早期走势预测最终是否成为高播放视频。

运行方式：python models/bilibili_timeseries_validation.py
输出：output/bilibili_timeseries_validation.txt
"""
import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DEFAULT_JSON_PATH = os.path.join(
    PROJECT_ROOT,
    'data',
    'bilibili_timeseries',
    'BilibiliVideoData_10000.json'
)

from preprocessing.data_preprocessing import (load_bilibili_timeseries_json,
                                              preprocess_bilibili_timeseries,
                                              save_processed_data)
from feature_engineering.feature_engineering import run_bilibili_timeseries_feature_engineering


def _safe_auc(y_true, y_prob):
    if pd.Series(y_true).nunique() < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


def _precision_at_top(y_true, y_prob, top_rate=0.1):
    n_top = max(1, int(np.ceil(len(y_true) * top_rate)))
    order = np.argsort(y_prob)[::-1][:n_top]
    return float(np.asarray(y_true)[order].mean())


def _evaluate(model, X_test, y_test, model_name, split_name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    return {
        'split': split_name,
        'model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': _safe_auc(y_test, y_prob),
        'PR-AUC': average_precision_score(y_test, y_prob),
        'Precision@Top10%': _precision_at_top(y_test, y_prob),
        'TN': int(cm[0][0]),
        'FP': int(cm[0][1]),
        'FN': int(cm[1][0]),
        'TP': int(cm[1][1]),
    }


def _make_models(y_train):
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    models = [
        ('Logistic Regression', LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        )),
        ('Random Forest', RandomForestClassifier(
            n_estimators=160,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        )),
    ]

    try:
        import xgboost as xgb
        scale_pos_weight = neg / pos if pos else 1
        models.append(('XGBoost', xgb.XGBClassifier(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos_weight,
            eval_metric='auc',
            random_state=42,
            n_jobs=-1,
        )))
    except ImportError:
        print('XGBoost 未安装，跳过')

    return models


def _run_split(data, feature_cols, split_name):
    if split_name == 'random':
        train, test = train_test_split(
            data,
            test_size=0.2,
            random_state=42,
            stratify=data['label'],
        )
    elif split_name == 'time':
        ordered = data.sort_values('start_time').reset_index(drop=True)
        split_idx = int(len(ordered) * 0.8)
        train = ordered.iloc[:split_idx].copy()
        test = ordered.iloc[split_idx:].copy()
    else:
        raise ValueError(f'未知切分方式: {split_name}')

    if train['label'].nunique() < 2 or test['label'].nunique() < 2:
        raise ValueError(f'{split_name} 切分后训练集或测试集只有单一类别')

    X_train = train[feature_cols]
    X_test = test[feature_cols]
    y_train = train['label']
    y_test = test['label']

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_cols, index=X_test.index
    )

    rows = []
    for model_name, model in _make_models(y_train):
        model.fit(X_train_scaled, y_train)
        rows.append(_evaluate(model, X_test_scaled, y_test, model_name, split_name))

    return rows, train, test


def _build_report(processed, feature_data, comparison, metadata, random_parts, time_parts):
    first_ratios = []
    window_ratios = []
    for _, row in processed.loc[feature_data.index].iterrows():
        times = json.loads(row['time_series'])
        views = json.loads(row['view_series'])
        cutoff = times[0] + metadata['early_hours'] * 3600
        view_at_window = [v for t, v in zip(times, views) if t <= cutoff][-1]
        final_views = row['final_view_count']
        first_ratios.append(views[0] / (final_views + 1))
        window_ratios.append(view_at_window / (final_views + 1))

    first_ratio = pd.Series(first_ratios)
    window_ratio = pd.Series(window_ratios)
    lines = []
    lines.append('B站 1 小时增长率时间序列原生验证报告')
    lines.append('=' * 70)
    lines.append(f'任务定义: 使用视频发布后前 {metadata["early_hours"]} 小时的增长率、互动比例和速度变化，预测其最终是否进入样本播放量前 20%。')
    lines.append('说明: 该实验用于补足旧 B站热搜验证缺少真实非爆款样本的问题；当前版本不使用播放量绝对值，避免把几乎等于最终播放量的特征输入模型。')
    lines.append('')
    lines.append(f'有效视频数: {len(processed):,}')
    lines.append(f'建模样本数: {len(feature_data):,}')
    lines.append(f'早期窗口: {metadata["early_hours"]} 小时（仅趋势形状，不含播放绝对值）')
    lines.append(f'爆款阈值: final_view_count >= {metadata["viral_threshold"]:,.0f}')
    lines.append(f'正样本数: {int(feature_data["label"].sum()):,} ({feature_data["label"].mean():.2%})')
    lines.append(f'负样本数: {int((feature_data["label"] == 0).sum()):,}')
    lines.append('')
    lines.append('早期观测与最终播放量关系:')
    lines.append(f'  首次观测播放量 / 最终播放量 中位数: {first_ratio.median():.2%}')
    lines.append(f'  {metadata["early_hours"]}小时播放量 / 最终播放量 中位数: {window_ratio.median():.2%}')
    lines.append(f'  {metadata["early_hours"]}小时播放量 / 最终播放量 P10-P90: {window_ratio.quantile(0.10):.2%} ~ {window_ratio.quantile(0.90):.2%}')
    lines.append('  解释: 首次观测播放量已接近最终累计播放量，因此本实验主动移除播放绝对值，仅保留增长率、互动比例等趋势形状特征。')
    lines.append('')
    lines.append('随机分层切分:')
    lines.append(f'  训练集: {len(random_parts[0]):,} 条, 爆款率 {random_parts[0]["label"].mean():.2%}')
    lines.append(f'  测试集: {len(random_parts[1]):,} 条, 爆款率 {random_parts[1]["label"].mean():.2%}')
    lines.append('')
    lines.append('时间切分:')
    lines.append(f'  训练集: {len(time_parts[0]):,} 条, 爆款率 {time_parts[0]["label"].mean():.2%}')
    lines.append(f'  测试集: {len(time_parts[1]):,} 条, 爆款率 {time_parts[1]["label"].mean():.2%}')
    lines.append('')
    lines.append('模型对比:')
    lines.append(comparison.round(4).to_string(index=False))
    lines.append('')
    lines.append('结论提示: ROC-AUC 衡量排序能力，PR-AUC 和 Precision@Top10% 更贴近从大量视频中筛选高潜力视频的运营场景。')
    return '\n'.join(lines)


def run_bilibili_timeseries_validation(json_path=DEFAULT_JSON_PATH, early_hours=1):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    raw = load_bilibili_timeseries_json(json_path)
    processed = preprocess_bilibili_timeseries(raw, early_hours=early_hours)
    save_processed_data(processed, 'bilibili_timeseries_processed.csv', OUTPUT_DIR)

    features, labels, metadata = run_bilibili_timeseries_feature_engineering(
        processed,
        early_hours=early_hours,
        threshold_percentile=80,
    )

    feature_data = features.copy()
    feature_data['label'] = labels.values
    feature_data['bilibili_id'] = processed.loc[features.index, 'bilibili_id'].values
    feature_data['uid'] = processed.loc[features.index, 'uid'].values
    feature_data['start_time'] = processed.loc[features.index, 'start_time'].values
    feature_cols = features.columns.tolist()

    feature_output = feature_data[['bilibili_id', 'uid', 'start_time', 'label'] + feature_cols]
    feature_output.to_csv(
        os.path.join(OUTPUT_DIR, f'bilibili_timeseries_features_{int(early_hours)}h_ratio.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    all_rows = []
    random_rows, random_train, random_test = _run_split(feature_data, feature_cols, 'random')
    all_rows.extend(random_rows)
    time_rows, time_train, time_test = _run_split(feature_data, feature_cols, 'time')
    all_rows.extend(time_rows)

    comparison = pd.DataFrame(all_rows)
    comparison.to_csv(
        os.path.join(OUTPUT_DIR, 'bilibili_timeseries_model_comparison.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    report = _build_report(
        processed,
        feature_data,
        comparison,
        metadata,
        (random_train, random_test),
        (time_train, time_test),
    )
    report_path = os.path.join(OUTPUT_DIR, 'bilibili_timeseries_validation.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(report)
    print(f'\n报告已保存: {report_path}')
    return comparison


if __name__ == '__main__':
    run_bilibili_timeseries_validation()
