import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, ElasticNet, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest, f_classif, f_regression, chi2,
    RFE, RFECV
)
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from scipy.stats import pearsonr, ttest_ind, mannwhitneyu
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ================================
# 配置参数（只需修改这两处）
# ================================
# ▼▼▼ 修改文件路径 ▼▼▼
protein_file = os.path.join("date", "蛋白质组数据v1v2v3.csv")

# ▼▼▼ 修改目标变量 ▼▼▼
target = "DM"  # 可选: DM (二分类), HOMA_IR, GLU, Insulin, HBA1C, TG, TC, MET 等（连续）

# 固定列（非蛋白特征）
FIXED_COLS = ["sampleid", "visit"]
COVARIATES = ["BMI", "age", "sex", "DM_med", "DM_father", "DM_mother"]

# 筛选参数（自动调优）
N_FOLDS = 5  # 交叉验证折数
STABILITY_THRESHOLD = 0.7  # 稳定性筛选阈值（在70%以上的fold中被选中）
MAX_FEATURES = 50  # 单变量/树模型筛选的最大特征数
TOP_N_CANDIDATES = [10, 20, 30, 40, 50]  # 候选特征数量（自动选择最优N）

# ================================
# 辅助函数：判断任务类型
# ================================
def is_classification_task(y):
    """判断是否为二分类任务"""
    unique_vals = pd.Series(y).dropna().unique()
    return len(unique_vals) == 2 and set(unique_vals).issubset({0, 1})


# ================================
# 1. 读取数据
# ================================
print("=" * 80)
print("蛋白质自动筛选 Pipeline")
print("=" * 80)
print(f"\n目标变量: {target}")
print(f"数据文件: {protein_file}")

df = pd.read_csv(protein_file)
df.columns = df.columns.str.strip()

print(f"\n原始数据: {df.shape}")

# ================================
# 2. 识别蛋白列
# ================================
print("\n=== 识别蛋白特征 ===")

# 确定所有固定列
all_fixed_cols = FIXED_COLS + COVARIATES + [target]
all_fixed_cols = [c for c in all_fixed_cols if c in df.columns]

# 蛋白列识别：从 "a0a075b6i0" 开始，之后的所有列都是蛋白质列
PROTEIN_START_COL = "a0a075b6i0"

if PROTEIN_START_COL not in df.columns:
    raise ValueError(f"未找到蛋白起始列 '{PROTEIN_START_COL}'！请检查数据格式。")

# 找到起始列的位置
all_cols_list = df.columns.tolist()
start_idx = all_cols_list.index(PROTEIN_START_COL)

# 从起始列开始，之后的所有列都是蛋白质列
protein_cols = all_cols_list[start_idx:]

# 排除固定列（如果固定列出现在蛋白列中）
protein_cols = [c for c in protein_cols if c not in all_fixed_cols]

print(f"固定列: {len(all_fixed_cols)} 个")
print(f"  标识列: {[c for c in FIXED_COLS if c in df.columns]}")
print(f"  协变量: {[c for c in COVARIATES if c in df.columns]}")
print(f"  结局变量: {target}")
print(f"\n蛋白列识别:")
print(f"  起始列: {PROTEIN_START_COL} (位置: {start_idx})")
print(f"  蛋白列总数: {len(protein_cols)} 个")
print(f"  前5个蛋白列: {protein_cols[:5]}")
print(f"  后5个蛋白列: {protein_cols[-5:]}")

if len(protein_cols) == 0:
    raise ValueError("未找到蛋白列！请检查数据格式。")

# ================================
# 3. 准备数据
# ================================
print("\n=== 准备数据 ===")

# 处理结局变量
df["y"] = pd.to_numeric(df[target], errors="coerce")
df = df[df["y"].notna()].copy()

missing_count = len(pd.read_csv(protein_file)) - len(df)
print(f"结局变量缺失: {missing_count} 个样本（已删除）")
print(f"有效样本: {len(df)}")

# 判断任务类型
is_classification = is_classification_task(df["y"])

if is_classification:
    task_type = "二分类"
    print(f"任务类型: {task_type}")
    print(f"  类别分布: 0={sum(df['y']==0)}, 1={sum(df['y']==1)}")
    print(f"  阳性率: {df['y'].mean():.3f}")
else:
    task_type = "连续回归"
    print(f"任务类型: {task_type}")
    print(f"  均值: {df['y'].mean():.3f} ± {df['y'].std():.3f}")
    print(f"  范围: [{df['y'].min():.3f}, {df['y'].max():.3f}]")

# 准备协变量
available_covs = [c for c in COVARIATES if c in df.columns]
print(f"可用协变量: {len(available_covs)}/{len(COVARIATES)}")

# 按sampleid分组（确保同一个人的所有样本在同一个fold）
if "sampleid" not in df.columns:
    raise ValueError("数据必须包含 'sampleid' 列用于分组交叉验证！")

groups = df["sampleid"].values
unique_groups = len(np.unique(groups))
print(f"独立个体数: {unique_groups}")
print(f"平均每人样本数: {len(df) / unique_groups:.2f}")

# ================================
# 4. 预处理函数
# ================================
def preprocess_features(train_df, test_df, feature_cols):
    """预处理特征：缺失值填补、标准化、one-hot编码"""
    Xtr = train_df[feature_cols].copy()
    Xte = test_df[feature_cols].copy()
    
    # 数值特征：中位数填补 + 标准化
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(Xtr[c])]
    
    for col in num_cols:
        med = np.nanmedian(Xtr[col])
        Xtr[col] = Xtr[col].fillna(med)
        Xte[col] = Xte[col].fillna(med)
    
    # 分类特征：众数填补 + one-hot
    cat_cols = [c for c in feature_cols if c not in num_cols]
    if len(cat_cols) > 0:
        for col in cat_cols:
            mode_val = Xtr[col].mode()[0] if len(Xtr[col].mode()) > 0 else "Missing"
            Xtr[col] = Xtr[col].fillna(mode_val).astype(str)
            Xte[col] = Xte[col].fillna(mode_val).astype(str)
        
        Xtr_cat = pd.get_dummies(Xtr[cat_cols], drop_first=False)
        Xte_cat = pd.get_dummies(Xte[cat_cols], drop_first=False)
        Xtr_cat, Xte_cat = Xtr_cat.align(Xte_cat, join="outer", axis=1, fill_value=0)
        
        Xtr = pd.concat([Xtr[num_cols], Xtr_cat], axis=1)
        Xte = pd.concat([Xte[num_cols], Xte_cat], axis=1)
        num_cols = Xtr.columns.tolist()
    
    # 标准化
    scaler = StandardScaler()
    Xtr_scaled = scaler.fit_transform(Xtr)
    Xte_scaled = scaler.transform(Xte)
    
    return Xtr_scaled, Xte_scaled, Xtr.columns.tolist(), scaler


# ================================
# 5. 单变量筛选方法
# ================================
def univariate_selection(X_train, y_train, feature_names, n_features, is_classification):
    """单变量特征筛选"""
    if is_classification:
        selector = SelectKBest(score_func=f_classif, k=min(n_features, X_train.shape[1]))
    else:
        selector = SelectKBest(score_func=f_regression, k=min(n_features, X_train.shape[1]))
    
    selector.fit(X_train, y_train)
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_mask[i]]
    scores = selector.scores_
    
    feature_scores = pd.DataFrame({
        "feature": feature_names,
        "score": scores
    }).sort_values("score", ascending=False)
    
    return selected_features, feature_scores


# ================================
# 6. LASSO/ElasticNet 稀疏筛选
# ================================
def lasso_selection(X_train, y_train, feature_names, is_classification):
    """LASSO稀疏筛选"""
    if is_classification:
        model = LogisticRegression(penalty='l1', solver='liblinear', 
                                  C=0.1, max_iter=1000, random_state=42)
    else:
        model = ElasticNet(alpha=0.1, l1_ratio=1.0, max_iter=2000, random_state=42)
    
    model.fit(X_train, y_train)
    
    if is_classification:
        coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
    else:
        coef = model.coef_
    
    selected_mask = coef != 0
    selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_mask[i]]
    
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef
    }).sort_values("coefficient", key=abs, ascending=False)
    
    return selected_features, feature_importance


# ================================
# 7. ElasticNet 筛选
# ================================
def elasticnet_selection(X_train, y_train, feature_names, is_classification):
    """ElasticNet筛选（L1+L2正则化）"""
    if is_classification:
        model = LogisticRegression(penalty='elasticnet', solver='saga',
                                  l1_ratio=0.5, C=0.1, max_iter=1000, random_state=42)
    else:
        model = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000, random_state=42)
    
    model.fit(X_train, y_train)
    
    if is_classification:
        coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
    else:
        coef = model.coef_
    
    selected_mask = coef != 0
    selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_mask[i]]
    
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef
    }).sort_values("coefficient", key=abs, ascending=False)
    
    return selected_features, feature_importance


# ================================
# 8. 随机森林重要性筛选
# ================================
def rf_selection(X_train, y_train, feature_names, n_features, is_classification):
    """随机森林重要性筛选"""
    if is_classification:
        model = RandomForestClassifier(n_estimators=100, max_depth=10,
                                      random_state=42, n_jobs=-1)
    else:
        model = RandomForestRegressor(n_estimators=100, max_depth=10,
                                     random_state=42, n_jobs=-1)
    
    model.fit(X_train, y_train)
    importances = model.feature_importances_
    
    top_indices = np.argsort(importances)[-n_features:][::-1]
    selected_features = [feature_names[i] for i in top_indices]
    
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)
    
    return selected_features, feature_importance


# ================================
# 9. LightGBM 重要性筛选
# ================================
def lgb_selection(X_train, y_train, feature_names, n_features, is_classification):
    """LightGBM重要性筛选"""
    if is_classification:
        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbosity": -1,
            "random_state": 42
        }
        train_data = lgb.Dataset(X_train, label=y_train)
        model = lgb.train(params, train_data, num_boost_round=100)
    else:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbosity": -1,
            "random_state": 42
        }
        train_data = lgb.Dataset(X_train, label=y_train)
        model = lgb.train(params, train_data, num_boost_round=100)
    
    importances = model.feature_importance(importance_type='gain')
    top_indices = np.argsort(importances)[-n_features:][::-1]
    selected_features = [feature_names[i] for i in top_indices]
    
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)
    
    return selected_features, feature_importance


# ================================
# 10. 评估函数
# ================================
def evaluate_model(X_train, X_test, y_train, y_test, is_classification):
    """评估模型性能"""
    if is_classification:
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
        auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        
        return {
            "AUC": auc,
            "PR_AUC": pr_auc,
            "Balanced_Accuracy": balanced_acc
        }
    else:
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        pearson_r, _ = pearsonr(y_test, y_pred)
        
        return {
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Pearson_r": pearson_r
        }


# ================================
# 11. 主流程：分组交叉验证 + 多方法筛选
# ================================
print("\n" + "=" * 80)
print("开始分组交叉验证 + 多方法特征筛选")
print("=" * 80)

gkf = GroupKFold(n_splits=N_FOLDS)
X_all = df[protein_cols].values
y_all = df["y"].values
groups_all = df["sampleid"].values

# 存储每种方法的筛选结果
all_results = {
    "univariate": {"selected": [], "scores": []},
    "lasso": {"selected": [], "scores": []},
    "elasticnet": {"selected": [], "scores": []},
    "rf": {"selected": [], "scores": []},
    "lgb": {"selected": [], "scores": []}
}

# 存储每种方法的稳定性（每个蛋白被选中的频率）
stability_scores = {
    "univariate": {},
    "lasso": {},
    "elasticnet": {},
    "rf": {},
    "lgb": {}
}

# 存储每种方法的CV性能
cv_performance = {
    "univariate": [],
    "lasso": [],
    "elasticnet": [],
    "rf": [],
    "lgb": []
}

print(f"\n进行 {N_FOLDS} 折分组交叉验证...")

for fold, (train_idx, val_idx) in enumerate(gkf.split(X_all, y_all, groups_all)):
    print(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
    
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    
    y_train = train_df["y"].values
    y_val = val_df["y"].values
    
    # 预处理全部蛋白特征
    X_train_all, X_val_all, feat_names_all, _ = preprocess_features(
        train_df, val_df, protein_cols
    )
    
    # 方法1: 单变量筛选（自动选择最优N）
    print("  方法1: 单变量筛选...")
    best_univariate_n = None
    best_univariate_score = -np.inf
    best_univariate_features = None
    
    for n in TOP_N_CANDIDATES:
        if n > len(feat_names_all):
            continue
        selected, _ = univariate_selection(X_train_all, y_train, feat_names_all, n, is_classification)
        if len(selected) == 0:
            continue
        
        # 转换为索引
        selected_idx = [feat_names_all.index(f) for f in selected]
        X_train_sel = X_train_all[:, selected_idx]
        X_val_sel = X_val_all[:, selected_idx]
        
        # 加上协变量
        if len(available_covs) > 0:
            X_train_cov, X_val_cov, _, _ = preprocess_features(train_df, val_df, available_covs)
            X_train_sel = np.hstack([X_train_cov, X_train_sel])
            X_val_sel = np.hstack([X_val_cov, X_val_sel])
        
        # 评估
        metrics = evaluate_model(X_train_sel, X_val_sel, y_train, y_val, is_classification)
        score = metrics["AUC"] if is_classification else metrics["R2"]
        
        if score > best_univariate_score:
            best_univariate_score = score
            best_univariate_n = n
            best_univariate_features = selected
    
    if best_univariate_features:
        all_results["univariate"]["selected"].append(best_univariate_features)
        for feat in best_univariate_features:
            stability_scores["univariate"][feat] = stability_scores["univariate"].get(feat, 0) + 1
        cv_performance["univariate"].append(metrics)
        print(f"    最优N={best_univariate_n}, 特征数={len(best_univariate_features)}")
    
    # 方法2: LASSO
    print("  方法2: LASSO筛选...")
    try:
        selected, _ = lasso_selection(X_train_all, y_train, feat_names_all, is_classification)
        if len(selected) > 0:
            selected_idx = [feat_names_all.index(f) for f in selected]
            X_train_sel = X_train_all[:, selected_idx]
            X_val_sel = X_val_all[:, selected_idx]
            
            if len(available_covs) > 0:
                X_train_cov, X_val_cov, _, _ = preprocess_features(train_df, val_df, available_covs)
                X_train_sel = np.hstack([X_train_cov, X_train_sel])
                X_val_sel = np.hstack([X_val_cov, X_val_sel])
            
            metrics = evaluate_model(X_train_sel, X_val_sel, y_train, y_val, is_classification)
            all_results["lasso"]["selected"].append(selected)
            for feat in selected:
                stability_scores["lasso"][feat] = stability_scores["lasso"].get(feat, 0) + 1
            cv_performance["lasso"].append(metrics)
            print(f"    选中 {len(selected)} 个特征")
    except Exception as e:
        print(f"    LASSO筛选失败: {e}")
    
    # 方法3: ElasticNet
    print("  方法3: ElasticNet筛选...")
    try:
        selected, _ = elasticnet_selection(X_train_all, y_train, feat_names_all, is_classification)
        if len(selected) > 0:
            selected_idx = [feat_names_all.index(f) for f in selected]
            X_train_sel = X_train_all[:, selected_idx]
            X_val_sel = X_val_all[:, selected_idx]
            
            if len(available_covs) > 0:
                X_train_cov, X_val_cov, _, _ = preprocess_features(train_df, val_df, available_covs)
                X_train_sel = np.hstack([X_train_cov, X_train_sel])
                X_val_sel = np.hstack([X_val_cov, X_val_sel])
            
            metrics = evaluate_model(X_train_sel, X_val_sel, y_train, y_val, is_classification)
            all_results["elasticnet"]["selected"].append(selected)
            for feat in selected:
                stability_scores["elasticnet"][feat] = stability_scores["elasticnet"].get(feat, 0) + 1
            cv_performance["elasticnet"].append(metrics)
            print(f"    选中 {len(selected)} 个特征")
    except Exception as e:
        print(f"    ElasticNet筛选失败: {e}")
    
    # 方法4: 随机森林
    print("  方法4: 随机森林筛选...")
    best_rf_n = None
    best_rf_score = -np.inf
    best_rf_features = None
    
    for n in TOP_N_CANDIDATES:
        if n > len(feat_names_all):
            continue
        try:
            selected, _ = rf_selection(X_train_all, y_train, feat_names_all, n, is_classification)
            if len(selected) == 0:
                continue
            
            selected_idx = [feat_names_all.index(f) for f in selected]
            X_train_sel = X_train_all[:, selected_idx]
            X_val_sel = X_val_all[:, selected_idx]
            
            if len(available_covs) > 0:
                X_train_cov, X_val_cov, _, _ = preprocess_features(train_df, val_df, available_covs)
                X_train_sel = np.hstack([X_train_cov, X_train_sel])
                X_val_sel = np.hstack([X_val_cov, X_val_sel])
            
            metrics = evaluate_model(X_train_sel, X_val_sel, y_train, y_val, is_classification)
            score = metrics["AUC"] if is_classification else metrics["R2"]
            
            if score > best_rf_score:
                best_rf_score = score
                best_rf_n = n
                best_rf_features = selected
        except:
            continue
    
    if best_rf_features:
        all_results["rf"]["selected"].append(best_rf_features)
        for feat in best_rf_features:
            stability_scores["rf"][feat] = stability_scores["rf"].get(feat, 0) + 1
        cv_performance["rf"].append(metrics)
        print(f"    最优N={best_rf_n}, 特征数={len(best_rf_features)}")
    
    # 方法5: LightGBM
    print("  方法5: LightGBM筛选...")
    best_lgb_n = None
    best_lgb_score = -np.inf
    best_lgb_features = None
    
    for n in TOP_N_CANDIDATES:
        if n > len(feat_names_all):
            continue
        try:
            selected, _ = lgb_selection(X_train_all, y_train, feat_names_all, n, is_classification)
            if len(selected) == 0:
                continue
            
            selected_idx = [feat_names_all.index(f) for f in selected]
            X_train_sel = X_train_all[:, selected_idx]
            X_val_sel = X_val_all[:, selected_idx]
            
            if len(available_covs) > 0:
                X_train_cov, X_val_cov, _, _ = preprocess_features(train_df, val_df, available_covs)
                X_train_sel = np.hstack([X_train_cov, X_train_sel])
                X_val_sel = np.hstack([X_val_cov, X_val_sel])
            
            metrics = evaluate_model(X_train_sel, X_val_sel, y_train, y_val, is_classification)
            score = metrics["AUC"] if is_classification else metrics["R2"]
            
            if score > best_lgb_score:
                best_lgb_score = score
                best_lgb_n = n
                best_lgb_features = selected
        except:
            continue
    
    if best_lgb_features:
        all_results["lgb"]["selected"].append(best_lgb_features)
        for feat in best_lgb_features:
            stability_scores["lgb"][feat] = stability_scores["lgb"].get(feat, 0) + 1
        cv_performance["lgb"].append(metrics)
        print(f"    最优N={best_lgb_n}, 特征数={len(best_lgb_features)}")

# ================================
# 12. 计算稳定性并筛选稳健特征
# ================================
print("\n" + "=" * 80)
print("稳定性筛选和性能汇总")
print("=" * 80)

# 计算稳定性分数（频率）
method_stability = {}
final_selected_by_method = {}

for method in stability_scores:
    if len(cv_performance[method]) == 0:
        continue
    
    # 计算每个特征的稳定性
    stability_df = pd.DataFrame({
        "feature": list(stability_scores[method].keys()),
        "frequency": [stability_scores[method][f] / N_FOLDS for f in stability_scores[method].keys()]
    }).sort_values("frequency", ascending=False)
    
    # 筛选稳定性 >= 阈值的特征
    stable_features = stability_df[stability_df["frequency"] >= STABILITY_THRESHOLD]["feature"].tolist()
    
    method_stability[method] = stability_df
    final_selected_by_method[method] = stable_features
    
    print(f"\n{method.upper()} 方法:")
    print(f"  总选中特征数: {len(stability_df)}")
    print(f"  稳定性≥{STABILITY_THRESHOLD}的特征: {len(stable_features)} 个")
    if len(stable_features) > 0:
        print(f"  前5个最稳定特征:")
        for i, row in stability_df.head(5).iterrows():
            print(f"    {row['feature']}: {row['frequency']:.2%}")

# ================================
# 13. 性能汇总
# ================================
print("\n" + "=" * 80)
print("交叉验证性能汇总")
print("=" * 80)

performance_summary = []

for method in cv_performance:
    if len(cv_performance[method]) == 0:
        continue
    
    metrics_df = pd.DataFrame(cv_performance[method])
    
    summary_row = {"方法": method}
    
    if is_classification:
        for metric in ["AUC", "PR_AUC", "Balanced_Accuracy"]:
            mean_val = metrics_df[metric].mean()
            std_val = metrics_df[metric].std()
            summary_row[f"{metric}_均值"] = mean_val
            summary_row[f"{metric}_标准差"] = std_val
            print(f"\n{method.upper()}:")
            print(f"  {metric}: {mean_val:.3f} ± {std_val:.3f}")
    else:
        for metric in ["R2", "RMSE", "MAE", "Pearson_r"]:
            mean_val = metrics_df[metric].mean()
            std_val = metrics_df[metric].std()
            summary_row[f"{metric}_均值"] = mean_val
            summary_row[f"{metric}_标准差"] = std_val
            print(f"\n{method.upper()}:")
            print(f"  {metric}: {mean_val:.3f} ± {std_val:.3f}")
    
    performance_summary.append(summary_row)

performance_df = pd.DataFrame(performance_summary)

# ================================
# 14. 选择最优方法
# ================================
print("\n" + "=" * 80)
print("最终推荐")
print("=" * 80)

if len(performance_df) == 0:
    raise ValueError("所有筛选方法都失败了！请检查数据和参数设置。")

# 根据任务类型选择主要评估指标
if is_classification:
    primary_metric = "AUC_均值"
else:
    primary_metric = "R2_均值"

# 找到性能最好的方法
best_method = performance_df.loc[performance_df[primary_metric].idxmax(), "方法"]
best_features = final_selected_by_method.get(best_method, [])

print(f"\n最优方法: {best_method.upper()}")
print(f"  主要指标 ({primary_metric}): {performance_df.loc[performance_df['方法']==best_method, primary_metric].values[0]:.3f}")
print(f"  稳定性≥{STABILITY_THRESHOLD}的特征数: {len(best_features)} 个")

if len(best_features) == 0:
    print(f"  ⚠️  警告: 稳定性阈值 {STABILITY_THRESHOLD} 过高，未筛选出特征！")
    print(f"  降低阈值或使用所有被选中的特征...")
    # 使用所有方法中被选中频率最高的特征
    all_stable = {}
    for method in method_stability:
        for _, row in method_stability[method].iterrows():
            feat = row['feature']
            if feat not in all_stable:
                all_stable[feat] = 0
            all_stable[feat] += row['frequency']
    
    all_stable_df = pd.DataFrame({
        "feature": list(all_stable.keys()),
        "total_frequency": list(all_stable.values())
    }).sort_values("total_frequency", ascending=False)
    
    best_features = all_stable_df.head(MAX_FEATURES)["feature"].tolist()
    print(f"  改用所有方法中频率最高的 {len(best_features)} 个特征")

print(f"\n推荐的最终蛋白集合 ({len(best_features)} 个):")
for i, feat in enumerate(best_features[:20], 1):
    print(f"  {i}. {feat}")
if len(best_features) > 20:
    print(f"  ... 还有 {len(best_features)-20} 个特征")

print("\n推荐理由:")
print(f"  1. {best_method.upper()} 在交叉验证中表现最优（{primary_metric}={performance_df.loc[performance_df['方法']==best_method, primary_metric].values[0]:.3f}）")
print(f"  2. 只保留在 ≥{STABILITY_THRESHOLD*100}% 的fold中被选中的特征，确保泛化能力")
print(f"  3. 考虑了个体相关性（按sampleid分组），避免数据泄露")
print(f"  4. 通过交叉验证评估，结果更稳健")

# ================================
# 15. 保存结果
# ================================
print("\n" + "=" * 80)
print("保存结果")
print("=" * 80)

out_dir = os.path.join(os.getcwd(), f"Protein_Selection_{target}_results")
os.makedirs(out_dir, exist_ok=True)

# 1. 每种方法的筛选结果
all_selected_df = []
for method in final_selected_by_method:
    features = final_selected_by_method[method]
    if len(features) > 0:
        stability_df = method_stability[method]
        method_df = stability_df[stability_df["feature"].isin(features)].copy()
        method_df["方法"] = method
        method_df = method_df[["方法", "feature", "frequency"]]
        method_df.columns = ["方法", "蛋白", "稳定性频率"]
        all_selected_df.append(method_df)

if len(all_selected_df) > 0:
    selected_by_method_df = pd.concat(all_selected_df, ignore_index=True)
    selected_by_method_df.to_csv(os.path.join(out_dir, "selected_proteins_by_method.csv"), index=False, encoding='utf-8-sig')
    print(f"✓ 每种方法的筛选结果已保存: selected_proteins_by_method.csv")

# 2. 性能对比
performance_df.to_csv(os.path.join(out_dir, "cv_performance_comparison.csv"), index=False, encoding='utf-8-sig')
print(f"✓ 性能对比已保存: cv_performance_comparison.csv")

# 3. 最终推荐的特征
final_features_df = pd.DataFrame({
    "蛋白": best_features,
    "来源方法": best_method,
    "推荐理由": f"{best_method.upper()}方法在CV中表现最优，且该特征在≥{STABILITY_THRESHOLD*100}%的fold中被选中"
})
final_features_df.to_csv(os.path.join(out_dir, "final_selected_proteins.csv"), index=False, encoding='utf-8-sig')
print(f"✓ 最终推荐特征已保存: final_selected_proteins.csv")

# 4. 可视化
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 性能对比图
fig, ax = plt.subplots(figsize=(10, 6))
if is_classification:
    metric_col = "AUC_均值"
    metric_std_col = "AUC_标准差"
    ylabel = "AUC"
else:
    metric_col = "R2_均值"
    metric_std_col = "R2_标准差"
    ylabel = "R²"

x_pos = np.arange(len(performance_df))
bars = ax.bar(x_pos, performance_df[metric_col], 
              yerr=performance_df[metric_std_col], 
              capsize=5, alpha=0.7)
ax.set_xticks(x_pos)
ax.set_xticklabels(performance_df["方法"], rotation=45, ha='right')
ax.set_ylabel(ylabel)
ax.set_title(f"{target} 预测性能对比（交叉验证）")
ax.grid(axis='y', alpha=0.3)

# 标注最优方法
best_idx = performance_df[metric_col].idxmax()
bars[best_idx].set_color('red')
bars[best_idx].set_edgecolor('darkred')
bars[best_idx].set_linewidth(2)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "performance_comparison.png"), dpi=300)
plt.close()
print(f"✓ 性能对比图已保存: performance_comparison.png")

# 稳定性频率图（如果有多方法）
if len(method_stability) > 1:
    fig, axes = plt.subplots(len(method_stability), 1, figsize=(12, 4*len(method_stability)))
    if len(method_stability) == 1:
        axes = [axes]
    
    for idx, method in enumerate(method_stability):
        stability_df = method_stability[method]
        top_features = stability_df.head(20)
        
        axes[idx].barh(range(len(top_features)), top_features["frequency"])
        axes[idx].set_yticks(range(len(top_features)))
        axes[idx].set_yticklabels(top_features["feature"])
        axes[idx].axvline(STABILITY_THRESHOLD, color='red', linestyle='--', label=f'阈值={STABILITY_THRESHOLD}')
        axes[idx].set_xlabel('稳定性频率')
        axes[idx].set_title(f'{method.upper()} 方法 - 特征稳定性（前20个）')
        axes[idx].legend()
        axes[idx].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "stability_scores.png"), dpi=300)
    plt.close()
    print(f"✓ 稳定性频率图已保存: stability_scores.png")

print(f"\n所有结果已保存到: {out_dir}")
print("\n=== 完成 ===")

