"""
模型训练模块
功能：
1. Logistic Regression 模型训练
2. Random Forest 模型训练
3. XGBoost 模型训练 (可选)
4. 模型评估 (Accuracy, Precision, Recall, F1, ROC-AUC, 混淆矩阵)
5. 模型效果对比
6. 使用 B站实时数据验证模型
"""
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
import pickle


def prepare_train_test(X, y, test_size=0.2, random_state=42, original_df=None, source='youtube'):
    """
    划分训练集和测试集，并进行标准化
    支持对UP主特征进行反泄露修正：仅在训练集上统计，映射到测试集
    参数:
        X: 特征矩阵 (DataFrame)
        y: 标签
        test_size: 测试集比例
        random_state: 随机种子
        original_df: 原始DataFrame，用于修正UP主特征泄露（含 channel_title/author 列）
        source: 'youtube' 或 'bilibili'
    返回:
        X_train, X_test, y_train, y_test, scaler, feature_names
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 保存列名
    feature_names = None
    if hasattr(X_train, 'columns'):
        feature_names = X_train.columns.tolist()

    # 修正UP主特征泄露：基于训练集统计重新计算
    if original_df is not None and source == 'youtube':
        author_col = 'channel_title'
        if author_col in original_df.columns:
            X_train, X_test = _fix_author_leakage(
                X_train, X_test, original_df, author_col
            )
            if feature_names is not None:
                feature_names = X_train.columns.tolist()

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 转回DataFrame保留列名
    if feature_names is not None:
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names, index=X_test.index)

    print(f"训练集: {X_train_scaled.shape[0]} 条")
    print(f"测试集: {X_test_scaled.shape[0]} 条")
    print(f"训练集爆款比例: {y_train.mean():.1%}")
    print(f"测试集爆款比例: {y_test.mean():.1%}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def _fix_author_leakage(X_train, X_test, original_df, author_col):
    """
    修正UP主特征泄露。
    将 author_influence, author_video_count, author_is_top
    从"全数据集统计"修正为"仅训练集统计"。
    """
    train_idx = X_train.index
    test_idx = X_test.index

    # 仅从训练集统计频道出现次数
    train_author_counts = original_df.loc[train_idx, author_col].value_counts()

    def _recompute(X_part, df_idx):
        X_part = X_part.copy()
        authors = original_df.loc[df_idx, author_col]

        masked_counts = authors.map(train_author_counts)
        masked_counts = masked_counts.fillna(1)  # 训练集未见过的频道，默认=1

        if 'author_influence' in X_part.columns:
            X_part['author_influence'] = np.log1p(masked_counts.values)

        if 'author_video_count' in X_part.columns:
            X_part['author_video_count'] = masked_counts.values.astype(float)

        if 'author_is_top' in X_part.columns:
            # 基于训练集的 author_influence 分位数
            train_influence = np.log1p(
                original_df.loc[train_idx, author_col]
                .map(train_author_counts).fillna(1)
            )
            threshold = train_influence.quantile(0.90)
            X_part['author_is_top'] = (X_part['author_influence'] >= threshold).astype(int)

        return X_part

    X_train = _recompute(X_train, train_idx)
    X_test = _recompute(X_test, test_idx)

    return X_train, X_test


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    评估模型性能
    返回评估指标字典
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        '模型名称': model_name,
        '准确率 (Accuracy)': accuracy_score(y_test, y_pred),
        '精确率 (Precision)': precision_score(y_test, y_pred, zero_division=0),
        '召回率 (Recall)': recall_score(y_test, y_pred, zero_division=0),
        'F1分数 (F1-Score)': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_prob),
        '混淆矩阵': confusion_matrix(y_test, y_pred),
        '预测概率': y_prob,
        '预测标签': y_pred,
        '真实标签': y_test.values
    }

    print(f"\n{'='*50}")
    print(f"  {model_name} 评估结果")
    print(f"{'='*50}")
    print(f"  准确率 (Accuracy):  {metrics['准确率 (Accuracy)']:.4f}")
    print(f"  精确率 (Precision): {metrics['精确率 (Precision)']:.4f}")
    print(f"  召回率 (Recall):    {metrics['召回率 (Recall)']:.4f}")
    print(f"  F1分数 (F1-Score):  {metrics['F1分数 (F1-Score)']:.4f}")
    print(f"  ROC-AUC:            {metrics['ROC-AUC']:.4f}")
    print(f"\n  分类报告:")
    print(classification_report(y_test, y_pred,
                                target_names=['非爆款', '爆款'],
                                zero_division=0))

    cm = metrics['混淆矩阵']
    print(f"  混淆矩阵:")
    print(f"    TN={cm[0][0]}, FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}, TP={cm[1][1]}")

    return metrics


def train_logistic_regression(X_train, y_train, X_test, y_test, cv_folds=5):
    """
    训练 Logistic Regression 模型
    """
    print("\n" + "=" * 60)
    print("训练 Logistic Regression 模型")
    print("=" * 60)

    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',  # 处理类别不平衡
        random_state=42,
        n_jobs=-1
    )

    # 交叉验证
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    print(f"交叉验证 ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # 训练
    model.fit(X_train, y_train)

    # 评估
    metrics = evaluate_model(model, X_test, y_test, "Logistic Regression")
    metrics['交叉验证分数'] = cv_scores
    metrics['模型对象'] = model

    return metrics


def train_random_forest(X_train, y_train, X_test, y_test,
                        n_estimators=100, cv_folds=5):
    """
    训练 Random Forest 模型
    """
    print("\n" + "=" * 60)
    print("训练 Random Forest 模型")
    print("=" * 60)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    # 交叉验证
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    print(f"交叉验证 ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # 训练
    model.fit(X_train, y_train)

    # 评估
    metrics = evaluate_model(model, X_test, y_test, "Random Forest")
    metrics['交叉验证分数'] = cv_scores
    metrics['模型对象'] = model

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': X_train.columns if hasattr(X_train, 'columns') else [f'f_{i}' for i in range(X_train.shape[1])],
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    metrics['特征重要性'] = feature_importance

    print("\nTop 10 重要特征:")
    for _, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    return metrics


def train_xgboost(X_train, y_train, X_test, y_test, cv_folds=5):
    """
    训练 XGBoost 模型
    """
    try:
        import xgboost as xgb
    except ImportError:
        print("XGBoost 未安装，跳过")
        return None

    print("\n" + "=" * 60)
    print("训练 XGBoost 模型")
    print("=" * 60)

    # 计算类别权重
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=8,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        eval_metric='auc'
    )

    # 交叉验证
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    print(f"交叉验证 ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # 训练
    model.fit(X_train, y_train)

    # 评估
    metrics = evaluate_model(model, X_test, y_test, "XGBoost")
    metrics['交叉验证分数'] = cv_scores
    metrics['模型对象'] = model

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': X_train.columns if hasattr(X_train, 'columns') else [f'f_{i}' for i in range(X_train.shape[1])],
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    metrics['特征重要性'] = feature_importance

    return metrics


def validate_on_bilibili(model, scaler, bilibili_features, bilibili_labels,
                         model_name="Model"):
    """
    使用 B站实时数据验证模型泛化能力
    这是本项目的核心创新点
    参数:
        model: 训练好的模型
        scaler: 标准化器
        bilibili_features: B站特征矩阵
        bilibili_labels: B站标签
        model_name: 模型名称
    返回:
        dict: 评估指标
    """
    if bilibili_features is None or bilibili_labels is None:
        print("未提供B站验证数据，跳过跨平台验证")
        return None

    print(f"\n{'='*60}")
    print(f"跨平台验证: {model_name} 在 B站数据上的表现")
    print(f"{'='*60}")

    X_bl_scaled = scaler.transform(bilibili_features)
    y_bl_pred = model.predict(X_bl_scaled)
    y_bl_prob = model.predict_proba(X_bl_scaled)[:, 1]

    metrics_bl = {
        '模型名称': f"{model_name} (B站验证)",
        '准确率 (Accuracy)': accuracy_score(bilibili_labels, y_bl_pred),
        '精确率 (Precision)': precision_score(bilibili_labels, y_bl_pred, zero_division=0),
        '召回率 (Recall)': recall_score(bilibili_labels, y_bl_pred, zero_division=0),
        'F1分数 (F1-Score)': f1_score(bilibili_labels, y_bl_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(bilibili_labels, y_bl_prob),
        '混淆矩阵': confusion_matrix(bilibili_labels, y_bl_pred),
        '预测概率': y_bl_prob,
        '预测标签': y_bl_pred,
        '真实标签': bilibili_labels.values
    }

    print(f"  准确率 (Accuracy):  {metrics_bl['准确率 (Accuracy)']:.4f}")
    print(f"  精确率 (Precision): {metrics_bl['精确率 (Precision)']:.4f}")
    print(f"  召回率 (Recall):    {metrics_bl['召回率 (Recall)']:.4f}")
    print(f"  F1分数 (F1-Score):  {metrics_bl['F1分数 (F1-Score)']:.4f}")
    print(f"  ROC-AUC:            {metrics_bl['ROC-AUC']:.4f}")

    cm = metrics_bl['混淆矩阵']
    print(f"  混淆矩阵: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")

    return metrics_bl


def compare_models(metrics_list):
    """
    比较所有模型的效果
    """
    print(f"\n{'='*70}")
    print("模型效果对比")
    print(f"{'='*70}")

    comparison = pd.DataFrame()
    for m in metrics_list:
        if m is None:
            continue
        row = {
            '模型': m['模型名称'],
            'Accuracy': m['准确率 (Accuracy)'],
            'Precision': m['精确率 (Precision)'],
            'Recall': m['召回率 (Recall)'],
            'F1-Score': m['F1分数 (F1-Score)'],
            'ROC-AUC': m['ROC-AUC']
        }
        comparison = pd.concat([comparison, pd.DataFrame([row])], ignore_index=True)

    comparison = comparison.set_index('模型')
    print(comparison.round(4).to_string())

    return comparison


def save_model(model, scaler, path, metadata=None):
    """保存模型、标准化器和业务元数据"""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    bundle = {'model': model, 'scaler': scaler}
    if metadata:
        bundle.update(metadata)
    with open(path, 'wb') as f:
        pickle.dump(bundle, f)
    print(f"模型已保存至: {path}")


def run_model_pipeline(X, y, feature_names=None, original_df=None, source='youtube'):
    """
    一键运行模型训练全流程
    参数:
        X: 特征矩阵
        y: 标签
        feature_names: 特征名列表
        original_df: 原始DataFrame，用于修正UP主特征泄露
        source: 'youtube' 或 'bilibili'
    """
    all_metrics = []

    # 1. 数据划分与标准化 (含UP主特征泄露修正)
    print("=" * 60)
    print("数据划分与标准化")
    if original_df is not None and source == 'youtube':
        print("  [√] UP主特征仅基于训练集统计，无标签泄露")
    print("=" * 60)
    X_train, X_test, y_train, y_test, scaler, returned_feature_names = prepare_train_test(
        X, y, original_df=original_df, source=source
    )
    if feature_names is None and returned_feature_names is not None:
        feature_names = returned_feature_names

    # 保存列名信息到X中 (用于特征重要性显示)
    if feature_names is not None:
        pass  # feature_names 信息保存在返回结果中

    # 2. 训练各模型
    lr_metrics = train_logistic_regression(X_train, y_train, X_test, y_test)
    all_metrics.append(lr_metrics)

    rf_metrics = train_random_forest(X_train, y_train, X_test, y_test)
    all_metrics.append(rf_metrics)

    xgb_metrics = train_xgboost(X_train, y_train, X_test, y_test)
    if xgb_metrics is not None:
        all_metrics.append(xgb_metrics)

    # 3. 模型对比
    comparison = compare_models(all_metrics)

    # 4. 找出最佳模型
    best_model_name = comparison['ROC-AUC'].idxmax()
    print(f"\n最佳模型: {best_model_name} (ROC-AUC: {comparison.loc[best_model_name, 'ROC-AUC']:.4f})")

    # 5. 打包返回结果
    results = {
        'all_metrics': all_metrics,
        'comparison': comparison,
        'best_model_name': best_model_name,
        'scaler': scaler,
        'feature_names': feature_names,
        'X_test': X_test,
        'y_test': y_test
    }

    # 保存最佳模型
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for m in all_metrics:
        if m is not None and m['模型名称'] == best_model_name:
            save_model(m['模型对象'], scaler,
                       os.path.join(OUTPUT_DIR, "best_model.pkl"))

    return results


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    features_path = os.path.join(OUTPUT_DIR, "features_labeled.csv")

    if os.path.exists(features_path):
        df = pd.read_csv(features_path)
        label_col = 'label'
        if label_col in df.columns:
            y = df[label_col]
            X = df.drop(columns=[label_col])
            feature_names = X.columns.tolist()
            print(f"加载特征数据: {X.shape[0]} 条, {X.shape[1]} 个特征")

            results = run_model_pipeline(X, y, feature_names)
        else:
            print("特征文件中未找到 'label' 列")
    else:
        print(f"未找到特征文件: {features_path}")
        print("请先运行 feature_engineering.py")