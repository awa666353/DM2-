import pandas as pd
import lightgbm as lgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, classification_report, \
    precision_recall_curve  # 添加这个
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 1. 数据加载和预处理
print("=== 数据加载 ===")
file = r"C:\\Users\\lhy20\\Desktop\\model-input-1617all.csv"
df = pd.read_csv(file)

X = df.drop(columns=['id', 'label'])
y = df['label']

# 显示数据基本信息
print(f"数据形状: {X.shape}")
print(f"标签分布: 0={sum(y == 0)}, 1={sum(y == 1)}")
print(f"阳性比例: {y.mean():.3f}")

# 计算类别权重
neg_count = (y == 0).sum()
pos_count = (y == 1).sum()
scale_pos_weight = neg_count / pos_count
print(f"类别权重 scale_pos_weight: {scale_pos_weight:.2f}")

# 数据拆分
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"训练集: {X_train.shape}, 验证集: {X_valid.shape}")

# 创建LightGBM数据集
train_data = lgb.Dataset(X_train, label=y_train)
valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)


# 2. 定义Optuna优化目标函数
def objective(trial):
    """Optuna优化目标函数"""

    # 超参数搜索空间 - 简化版本，避免过拟合
    param = {
        'objective': 'binary',
        'metric': 'auc',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'random_state': 42,

        # 学习率和迭代控制 - 更保守的范围
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),  # 缩小范围
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),  # 减少最大迭代

        # 树结构参数 - 防止过拟合
        'num_leaves': trial.suggest_int('num_leaves', 10, 50),  # 大幅减小
        'max_depth': trial.suggest_int('max_depth', 3, 6),  # 减小深度
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 100),  # 增加最小值
        'min_child_weight': trial.suggest_float('min_child_weight', 1e-2, 1.0, log=True),  # 增加最小值

        # 采样参数
        'subsample': trial.suggest_float('subsample', 0.7, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),

        # 正则化参数 - 更强的正则化
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-2, 1.0, log=True),  # 增加最小值
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-2, 1.0, log=True),  # 增加最小值

        # 处理不平衡数据
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 3.0, 6.0),  # 缩小范围

        # 其他参数
        'max_bin': trial.suggest_int('max_bin', 100, 200),
    }

    try:
        # 训练模型
        model = lgb.train(
            param,
            train_data,
            valid_sets=[valid_data],
            num_boost_round=param['n_estimators'],
            callbacks=[
                lgb.early_stopping(50, verbose=False),  # 更早停止
                lgb.log_evaluation(0)
            ]
        )

        # 预测并计算AUC
        pred_prob = model.predict(X_valid)
        auc_score = roc_auc_score(y_valid, pred_prob)

        return auc_score

    except Exception as e:
        print(f"试验失败: {e}")
        return 0.0


# 3. 运行Optuna优化
print("\n=== 开始自动调参 ===")
study = optuna.create_study(direction='maximize')

# 只运行50次试验，避免过拟合
study.optimize(objective, n_trials=50, show_progress_bar=True)

# 4. 输出调参结果
print("\n=== 调参完成 ===")
print(f"最佳AUC: {study.best_value:.6f}")
print("最佳参数:")
for key, value in study.best_params.items():
    print(f"  {key}: {value}")

# 5. 用最佳参数重新训练最终模型
print("\n=== 使用最佳参数训练最终模型 ===")
best_params = study.best_params.copy()

final_params = {
    'objective': 'binary',
    'metric': ['auc', 'binary_logloss'],
    'verbosity': 1,
    'boosting_type': 'gbdt',
    'random_state': 42,
}
final_params.update(best_params)

# 训练最终模型
final_model = lgb.train(
    final_params,
    train_data,
    valid_sets=[valid_data],
    num_boost_round=1000,  # 设置足够大的值，让early stopping决定
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(50)
    ]
)

# 6. 最终模型评估
print("\n=== 最终模型评估 ===")
pred_prob = final_model.predict(X_valid)

# 寻找最佳阈值
precision, recall, thresholds = precision_recall_curve(y_valid, pred_prob)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
best_threshold = thresholds[np.argmax(f1_scores)]

pred_default = (pred_prob > 0.5).astype(int)
pred_optimized = (pred_prob > best_threshold).astype(int)

print(f"默认阈值(0.5)结果:")
print(f"  AUC: {roc_auc_score(y_valid, pred_prob):.6f}")
print(f"  ACC: {accuracy_score(y_valid, pred_default):.6f}")
print(f"  F1: {f1_score(y_valid, pred_default):.6f}")

print(f"\n优化阈值({best_threshold:.3f})结果:")
print(f"  AUC: {roc_auc_score(y_valid, pred_prob):.6f}")
print(f"  ACC: {accuracy_score(y_valid, pred_optimized):.6f}")
print(f"  F1: {f1_score(y_valid, pred_optimized):.6f}")

print(f"\n详细分类报告(优化阈值):")
print(classification_report(y_valid, pred_optimized))

# 7. 特征重要性分析
print("\n=== 特征重要性分析 ===")
importance_df = pd.DataFrame({
    'feature': X.columns,
    'importance': final_model.feature_importance()
}).sort_values('importance', ascending=False)

print("所有特征重要性:")
for i, row in importance_df.iterrows():
    print(f"  {row['feature']}: {row['importance']}")

# 8. 检查模型是否过拟合
print("\n=== 模型诊断 ===")
train_pred_prob = final_model.predict(X_train)
train_auc = roc_auc_score(y_train, train_pred_prob)
valid_auc = roc_auc_score(y_valid, pred_prob)

print(f"训练集AUC: {train_auc:.6f}")
print(f"验证集AUC: {valid_auc:.6f}")
print(f"AUC差距: {train_auc - valid_auc:.6f}")

if train_auc - valid_auc > 0.1:
    print("⚠️  警告: 模型可能过拟合!")
elif train_auc - valid_auc > 0.05:
    print("ℹ️  提示: 模型有轻微过拟合")
else:
    print("✅ 模型泛化能力良好")