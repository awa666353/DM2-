import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
import lightgbm as lgb
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# ================================
# 配置参数
# ================================
# ▼▼▼ 修改目标结局变量名称 ▼▼▼
TARGET = "HOMA_IR"  # 可选: GLU, Insulin, HBA1C, TG, TC, MET, HOMA_IR 等

# 文件路径
protein_file = os.path.join("date", "蛋白质组数据v1v2v3.csv")
microbe_file = os.path.join("date", "微生物组学数据v2v3.csv")

# 特征列表
proteins = [
    "p01024", "a0a0b4j1v6", "p04003", "p05546", "p35251", "a6nfn9",
    "p02760", "p08603", "q14587", "q4vnc0", "a0a0b4j1x5", "q13129",
    "p04004", "p05166", "p10643", "a6ngw2", "q15848", "q76n89",
    "q6zrv2", "p05452"
]

metabolomics_features = [
    "s__Alistipes_putredinis",
    "s__Bacteroides_vulgatus",
    "s__Clostridium_clostridioforme",
    "s__Coprococcus_comes",
    "s__Flavonifractor_plautii",
    "s__Gemmiger_formicilis",
    "s__Megasphaera_elsdenii",
    "s__Ruminococcus_torques",
    "s__Akkermansia_muciniphila",
    "s__Alistipes_indistinctus",
    "s__Alistipes_shahii",
    "s__Anaerostipes_hadrus",
    "s__Anaerotruncus_colihominis",
    "s__Bacteroides_cellulosilyticus",
    "s__Bacteroides_finegoldii"
]

covariates = ["BMI", "age", "sex", "DM_med", "DM_father", "DM_mother"]

id_col = "sampleid"
visit_col = "visit"

# ================================
# 1. 读取数据
# ================================
print("=" * 60)
print(f"多组学连续结局预测: {TARGET}")
print("=" * 60)

print("\n=== 读取数据 ===")
protein_df = pd.read_csv(protein_file)
microbe_df = pd.read_csv(microbe_file)

# 清理列名
protein_df.columns = protein_df.columns.str.strip()
microbe_df.columns = microbe_df.columns.str.strip()

print(f"蛋白质数据: {protein_df.shape}")
print(f"微生物数据: {microbe_df.shape}")

# 检查目标变量是否存在
if TARGET not in protein_df.columns:
    available_targets = [c for c in protein_df.columns if c.upper() in 
                        ['GLU', 'INSULIN', 'HBA1C', 'TG', 'TC', 'MET', 'HOMA_IR']]
    raise ValueError(f"目标变量 '{TARGET}' 不在蛋白质表中！\n"
                     f"可用变量: {available_targets if available_targets else '未找到常见结局变量'}")

# ================================
# 2. 合并数据（left join）
# ================================
print("\n=== 合并数据 ===")
df_all = protein_df.merge(
    microbe_df,
    on=[id_col, visit_col],
    how="left",
    suffixes=("", "_micro")
)

print(f"合并后样本数: {len(df_all)}")
print(f"独立个体数: {df_all[id_col].nunique()}")
print(f"Visit: {sorted(df_all[visit_col].dropna().unique())}")

# ================================
# 3. 准备结局和特征
# ================================
print("\n=== 准备特征和结局 ===")

# 处理结局变量
print(f"\n检查结局变量 '{TARGET}' 的缺失情况...")
df_all["y"] = pd.to_numeric(df_all[TARGET], errors="coerce")

# 统计缺失情况
total_samples = len(df_all)
missing_count = df_all["y"].isna().sum()
missing_rate = missing_count / total_samples * 100

print(f"  总样本数: {total_samples}")
print(f"  缺失样本数: {missing_count}")
print(f"  缺失率: {missing_rate:.2f}%")

if missing_count == total_samples:
    raise ValueError(f"目标变量 '{TARGET}' 全部为缺失值！无法建模。")

# 删除结局变量缺失的样本（回归任务必须）
df_all = df_all[df_all["y"].notna()].copy()
valid_samples = len(df_all)

print(f"  保留有效样本数: {valid_samples}")
if missing_rate > 0:
    print(f"  ⚠️  已删除 {missing_count} 个结局变量缺失的样本")

# 检查是否有异常值（极端离群值）
y_values = df_all["y"].values
q1, q3 = np.percentile(y_values, [25, 75])
iqr = q3 - q1
lower_bound = q1 - 3 * iqr  # 使用3倍IQR检测极端异常值
upper_bound = q3 + 3 * iqr
outliers = ((y_values < lower_bound) | (y_values > upper_bound)).sum()

print(f"\n结局变量 {TARGET} 统计信息:")
print(f"  均值: {df_all['y'].mean():.3f}")
print(f"  标准差: {df_all['y'].std():.3f}")
print(f"  中位数: {df_all['y'].median():.3f}")
print(f"  范围: [{df_all['y'].min():.3f}, {df_all['y'].max():.3f}]")
if outliers > 0:
    print(f"  ⚠️  检测到 {outliers} 个可能的极端异常值（3倍IQR以外）")
    print(f"  正常范围: [{lower_bound:.3f}, {upper_bound:.3f}]")

# 检查特征可用性
available_proteins = [c for c in proteins if c in df_all.columns]
available_microbes = [c for c in metabolomics_features if c in df_all.columns]
available_covs = [c for c in covariates if c in df_all.columns]

print(f"\n可用特征:")
print(f"  蛋白质特征: {len(available_proteins)}/{len(proteins)}")
print(f"  微生物特征: {len(available_microbes)}/{len(metabolomics_features)}")
print(f"  协变量: {len(available_covs)}/{len(covariates)}")

if len(available_proteins) == 0:
    raise ValueError("没有可用的蛋白质特征！")
if len(available_microbes) == 0:
    print("⚠️  警告: 没有可用的微生物特征，将只运行蛋白质模型")

# ================================
# 4. 缺失值填补预处理函数
# ================================
def median_impute_scale(train_df, test_df, cols):
    """对数值特征进行中位数填补和标准化，分类特征进行one-hot编码"""
    Xtr = train_df[cols].copy()
    Xte = test_df[cols].copy()
    
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(Xtr[c])]
    cat_cols = [c for c in cols if c not in num_cols]
    
    # 数值特征：中位数填补
    for c in num_cols:
        med = np.nanmedian(Xtr[c])
        Xtr[c] = Xtr[c].fillna(med)
        Xte[c] = Xte[c].fillna(med)
    
    # 分类特征：one-hot编码
    if len(cat_cols) > 0:
        for c in cat_cols:
            Xtr[c] = Xtr[c].fillna("Missing").astype(str)
            Xte[c] = Xte[c].fillna("Missing").astype(str)
        
        Xtr_cat = pd.get_dummies(Xtr[cat_cols], drop_first=False)
        Xte_cat = pd.get_dummies(Xte[cat_cols], drop_first=False)
        Xtr_cat, Xte_cat = Xtr_cat.align(Xte_cat, join="outer", axis=1, fill_value=0)
        
        Xtr = pd.concat([Xtr[num_cols], Xtr_cat], axis=1)
        Xte = pd.concat([Xte[num_cols], Xte_cat], axis=1)
    
    # 标准化
    scaler = StandardScaler()
    Xtr_scaled = scaler.fit_transform(Xtr)
    Xte_scaled = scaler.transform(Xte)
    
    return Xtr_scaled, Xte_scaled, Xtr.columns.tolist(), scaler

# ================================
# 5. 按sampleid分组切分训练/测试
# ================================
print("\n=== 数据切分 ===")

# 再次确认结局变量无缺失（双重检查）
if df_all["y"].isna().any():
    raise ValueError("错误：切分前仍存在结局变量缺失！请检查数据清理步骤。")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df_all, groups=df_all[id_col]))

train_df = df_all.iloc[train_idx].copy()
test_df = df_all.iloc[test_idx].copy()

# 提取结局变量（再次确认无缺失）
y_train = train_df["y"].values
y_test = test_df["y"].values

# 检查训练集和测试集的结局变量（确保无缺失和无穷值）
if not np.isfinite(y_train).all():
    raise ValueError("错误：训练集结局变量存在缺失或无穷值！")
if not np.isfinite(y_test).all():
    raise ValueError("错误：测试集结局变量存在缺失或无穷值！")

print(f"训练集: {len(train_df)} 样本, {train_df[id_col].nunique()} 个独立个体")
print(f"  结局变量均值: {y_train.mean():.3f} ± {y_train.std():.3f}")
print(f"  结局变量范围: [{y_train.min():.3f}, {y_train.max():.3f}]")
print(f"  结局变量缺失: {np.isnan(y_train).sum()} 个")
print(f"测试集: {len(test_df)} 样本, {test_df[id_col].nunique()} 个独立个体")
print(f"  结局变量均值: {y_test.mean():.3f} ± {y_test.std():.3f}")
print(f"  结局变量范围: [{y_test.min():.3f}, {y_test.max():.3f}]")
print(f"  结局变量缺失: {np.isnan(y_test).sum()} 个")

# ================================
# 6. 模型1: 蛋白质组回归（ElasticNet + GroupKFold CV）
# ================================
print("\n" + "=" * 60)
print("模型1: 蛋白质组回归 (ElasticNet)")
print("=" * 60)

X_protein_train, X_protein_test, protein_feat_names, protein_scaler = median_impute_scale(
    train_df, test_df, available_proteins + available_covs
)

# 使用 GroupKFold 进行交叉验证获取 out-of-fold 预测
gkf = GroupKFold(n_splits=5)
oof_pred_protein_train = np.zeros(len(train_df))
protein_models = []

print("\n进行5折分组交叉验证...")
for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_protein_train, y_train, groups=train_df[id_col])):
    X_tr_fold = X_protein_train[tr_idx]
    X_val_fold = X_protein_train[val_idx]
    y_tr_fold = y_train[tr_idx]
    y_val_fold = y_train[val_idx]
    
    # ElasticNet回归
    model = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000, random_state=42)
    model.fit(X_tr_fold, y_tr_fold)
    protein_models.append(model)
    
    oof_pred_protein_train[val_idx] = model.predict(X_val_fold)
    
    fold_mae = mean_absolute_error(y_val_fold, oof_pred_protein_train[val_idx])
    fold_r2 = r2_score(y_val_fold, oof_pred_protein_train[val_idx])
    print(f"  Fold {fold+1}: MAE={fold_mae:.3f}, R²={fold_r2:.3f}")

# 在测试集上预测（使用所有模型平均或最后一个模型）
# 这里使用最后一个模型，也可以取平均
protein_model_final = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000, random_state=42)
protein_model_final.fit(X_protein_train, y_train)
pred_protein_train = protein_model_final.predict(X_protein_train)
pred_protein_test = protein_model_final.predict(X_protein_test)

# 计算训练集CV指标
cv_mae_protein = mean_absolute_error(y_train, oof_pred_protein_train)
cv_rmse_protein = np.sqrt(mean_squared_error(y_train, oof_pred_protein_train))
cv_r2_protein = r2_score(y_train, oof_pred_protein_train)
cv_corr_protein, _ = pearsonr(y_train, oof_pred_protein_train)

print(f"\n蛋白质模型 - 交叉验证结果:")
print(f"  MAE: {cv_mae_protein:.3f}")
print(f"  RMSE: {cv_rmse_protein:.3f}")
print(f"  R²: {cv_r2_protein:.3f}")
print(f"  Pearson r: {cv_corr_protein:.3f}")

# 测试集指标
test_mae_protein = mean_absolute_error(y_test, pred_protein_test)
test_rmse_protein = np.sqrt(mean_squared_error(y_test, pred_protein_test))
test_r2_protein = r2_score(y_test, pred_protein_test)
test_corr_protein, _ = pearsonr(y_test, pred_protein_test)

print(f"\n蛋白质模型 - 测试集结果:")
print(f"  MAE: {test_mae_protein:.3f}")
print(f"  RMSE: {test_rmse_protein:.3f}")
print(f"  R²: {test_r2_protein:.3f}")
print(f"  Pearson r: {test_corr_protein:.3f}")

# 特征重要性（回归系数）
protein_coef = pd.DataFrame({
    "feature": protein_feat_names,
    "coefficient": protein_model_final.coef_
}).sort_values("coefficient", key=abs, ascending=False)

print(f"\n蛋白质模型特征重要性 (前10个):")
print(protein_coef.head(10).to_string(index=False))

# ================================
# 7. 模型2: 微生物组回归（LightGBM Regressor）
# ================================
print("\n" + "=" * 60)
print("模型2: 微生物组回归 (LightGBM)")
print("=" * 60)

if len(available_microbes) > 0:
    X_microbe_train, X_microbe_test, microbe_feat_names, _ = median_impute_scale(
        train_df, test_df, available_microbes + available_covs
    )
    
    # 使用 GroupKFold 进行交叉验证获取 out-of-fold 预测
    oof_pred_microbe_train = np.zeros(len(train_df))
    microbe_models = []
    
    print("\n进行5折分组交叉验证...")
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_microbe_train, y_train, groups=train_df[id_col])):
        X_tr_fold = X_microbe_train[tr_idx]
        X_val_fold = X_microbe_train[val_idx]
        y_tr_fold = y_train[tr_idx]
        y_val_fold = y_train[val_idx]
        
        # LightGBM回归
        dtrain_fold = lgb.Dataset(X_tr_fold, label=y_tr_fold)
        dval_fold = lgb.Dataset(X_val_fold, label=y_val_fold, reference=dtrain_fold)
        
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_data_in_leaf": 30,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "seed": 42,
            "verbosity": -1
        }
        
        model = lgb.train(
            params,
            dtrain_fold,
            num_boost_round=1000,
            valid_sets=[dval_fold],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        microbe_models.append(model)
        
        oof_pred_microbe_train[val_idx] = model.predict(X_val_fold, num_iteration=model.best_iteration)
        
        fold_mae = mean_absolute_error(y_val_fold, oof_pred_microbe_train[val_idx])
        fold_r2 = r2_score(y_val_fold, oof_pred_microbe_train[val_idx])
        print(f"  Fold {fold+1}: MAE={fold_mae:.3f}, R²={fold_r2:.3f}")
    
    # 在全部训练集上训练最终模型
    dtrain_all = lgb.Dataset(X_microbe_train, label=y_train)
    dtest_all = lgb.Dataset(X_microbe_test, label=y_test, reference=dtrain_all)
    
    microbe_model_final = lgb.train(
        params,
        dtrain_all,
        num_boost_round=1000,
        valid_sets=[dtest_all],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    
    pred_microbe_train = microbe_model_final.predict(X_microbe_train, num_iteration=microbe_model_final.best_iteration)
    pred_microbe_test = microbe_model_final.predict(X_microbe_test, num_iteration=microbe_model_final.best_iteration)
    
    # 计算训练集CV指标
    cv_mae_microbe = mean_absolute_error(y_train, oof_pred_microbe_train)
    cv_rmse_microbe = np.sqrt(mean_squared_error(y_train, oof_pred_microbe_train))
    cv_r2_microbe = r2_score(y_train, oof_pred_microbe_train)
    cv_corr_microbe, _ = pearsonr(y_train, oof_pred_microbe_train)
    
    print(f"\n微生物模型 - 交叉验证结果:")
    print(f"  MAE: {cv_mae_microbe:.3f}")
    print(f"  RMSE: {cv_rmse_microbe:.3f}")
    print(f"  R²: {cv_r2_microbe:.3f}")
    print(f"  Pearson r: {cv_corr_microbe:.3f}")
    
    # 测试集指标
    test_mae_microbe = mean_absolute_error(y_test, pred_microbe_test)
    test_rmse_microbe = np.sqrt(mean_squared_error(y_test, pred_microbe_test))
    test_r2_microbe = r2_score(y_test, pred_microbe_test)
    test_corr_microbe, _ = pearsonr(y_test, pred_microbe_test)
    
    print(f"\n微生物模型 - 测试集结果:")
    print(f"  MAE: {test_mae_microbe:.3f}")
    print(f"  RMSE: {test_rmse_microbe:.3f}")
    print(f"  R²: {test_r2_microbe:.3f}")
    print(f"  Pearson r: {test_corr_microbe:.3f}")
    
    # 特征重要性
    microbe_importance = pd.DataFrame({
        "feature": microbe_feat_names,
        "importance": microbe_model_final.feature_importance(importance_type="gain")
    }).sort_values("importance", ascending=False)
    
    print(f"\n微生物模型特征重要性 (前10个):")
    print(microbe_importance.head(10).to_string(index=False))
else:
    oof_pred_microbe_train = None
    pred_microbe_train = None
    pred_microbe_test = None
    cv_mae_microbe = cv_rmse_microbe = cv_r2_microbe = cv_corr_microbe = np.nan
    test_mae_microbe = test_rmse_microbe = test_r2_microbe = test_corr_microbe = np.nan
    microbe_importance = None

# ================================
# 8. Stacking回归融合
# ================================
print("\n" + "=" * 60)
print("模型3: Stacking回归融合")
print("=" * 60)

if oof_pred_microbe_train is not None:
    # 使用 out-of-fold 预测作为 meta-features（避免数据泄露）
    stack_train_X = np.column_stack([oof_pred_protein_train, oof_pred_microbe_train])
    
    # Meta-regressor (ElasticNet)
    meta_model = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000, random_state=42)
    meta_model.fit(stack_train_X, y_train)
    
    # 在测试集上预测（使用最终模型的预测作为meta-features）
    stack_test_X = np.column_stack([pred_protein_test, pred_microbe_test])
    pred_stacking_test = meta_model.predict(stack_test_X)
    
    # 训练集上的stacking预测（仅用于参考）
    stack_train_final_X = np.column_stack([pred_protein_train, pred_microbe_train])
    pred_stacking_train = meta_model.predict(stack_train_final_X)
    
    # 测试集指标
    test_mae_stacking = mean_absolute_error(y_test, pred_stacking_test)
    test_rmse_stacking = np.sqrt(mean_squared_error(y_test, pred_stacking_test))
    test_r2_stacking = r2_score(y_test, pred_stacking_test)
    test_corr_stacking, _ = pearsonr(y_test, pred_stacking_test)
    
    print(f"\nStacking模型 - 测试集结果:")
    print(f"  MAE: {test_mae_stacking:.3f}")
    print(f"  RMSE: {test_rmse_stacking:.3f}")
    print(f"  R²: {test_r2_stacking:.3f}")
    print(f"  Pearson r: {test_corr_stacking:.3f}")
    
    print(f"\nMeta-model系数:")
    print(f"  蛋白质权重: {meta_model.coef_[0]:.3f}")
    print(f"  微生物权重: {meta_model.coef_[1]:.3f}")
else:
    pred_stacking_test = None
    test_mae_stacking = test_rmse_stacking = test_r2_stacking = test_corr_stacking = np.nan

# ================================
# 9. 评估汇总
# ================================
print("\n" + "=" * 60)
print("评估汇总")
print("=" * 60)

summary_data = {
    "模型": ["蛋白质模型", "微生物模型", "Stacking模型"],
    "测试集_MAE": [test_mae_protein, test_mae_microbe, test_mae_stacking],
    "测试集_RMSE": [test_rmse_protein, test_rmse_microbe, test_rmse_stacking],
    "测试集_R²": [test_r2_protein, test_r2_microbe, test_r2_stacking],
    "测试集_Pearson_r": [test_corr_protein, test_corr_microbe, test_corr_stacking],
    "交叉验证_MAE": [cv_mae_protein, cv_mae_microbe, np.nan],
    "交叉验证_RMSE": [cv_rmse_protein, cv_rmse_microbe, np.nan],
    "交叉验证_R²": [cv_r2_protein, cv_r2_microbe, np.nan],
    "交叉验证_Pearson_r": [cv_corr_protein, cv_corr_microbe, np.nan]
}

summary_df = pd.DataFrame(summary_data)
print("\n" + summary_df.to_string(index=False))

# ================================
# 10. 保存结果
# ================================
print("\n" + "=" * 60)
print("保存结果")
print("=" * 60)

out_dir = os.path.join(os.getcwd(), f"Regression_{TARGET}_results")
os.makedirs(out_dir, exist_ok=True)

# 保存预测结果
pred_results = test_df[[id_col, visit_col, "y"]].copy()
pred_results.rename(columns={"y": "y_true"}, inplace=True)
pred_results["pred_protein"] = pred_protein_test
if pred_microbe_test is not None:
    pred_results["pred_microbe"] = pred_microbe_test
    pred_results["pred_stack"] = pred_stacking_test

pred_results.to_csv(os.path.join(out_dir, f"predictions_{TARGET}.csv"), index=False)
print(f"✓ 预测结果已保存: {os.path.join(out_dir, f'predictions_{TARGET}.csv')}")

# 保存评估汇总
summary_df.to_csv(os.path.join(out_dir, f"evaluation_summary_{TARGET}.csv"), index=False)
print(f"✓ 评估汇总已保存: {os.path.join(out_dir, f'evaluation_summary_{TARGET}.csv')}")

# 保存特征重要性
protein_coef.to_csv(os.path.join(out_dir, f"protein_feature_importance_{TARGET}.csv"), index=False)
print(f"✓ 蛋白质特征重要性已保存")

if microbe_importance is not None:
    microbe_importance.to_csv(os.path.join(out_dir, f"microbe_feature_importance_{TARGET}.csv"), index=False)
    print(f"✓ 微生物特征重要性已保存")

# 绘制预测散点图
fig, axes = plt.subplots(1, 3 if pred_microbe_test is not None else 1, figsize=(15, 5) if pred_microbe_test is not None else (5, 5))
if pred_microbe_test is None:
    axes = [axes]

axes[0].scatter(y_test, pred_protein_test, alpha=0.6)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_xlabel("真实值")
axes[0].set_ylabel("预测值")
axes[0].set_title(f"蛋白质模型 (R²={test_r2_protein:.3f})")
axes[0].grid(alpha=0.3)

if pred_microbe_test is not None:
    axes[1].scatter(y_test, pred_microbe_test, alpha=0.6)
    axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[1].set_xlabel("真实值")
    axes[1].set_ylabel("预测值")
    axes[1].set_title(f"微生物模型 (R²={test_r2_microbe:.3f})")
    axes[1].grid(alpha=0.3)
    
    axes[2].scatter(y_test, pred_stacking_test, alpha=0.6)
    axes[2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[2].set_xlabel("真实值")
    axes[2].set_ylabel("预测值")
    axes[2].set_title(f"Stacking模型 (R²={test_r2_stacking:.3f})")
    axes[2].grid(alpha=0.3)

plt.suptitle(f"{TARGET} 预测结果对比", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, f"prediction_scatter_{TARGET}.png"), dpi=300)
print(f"✓ 预测散点图已保存: {os.path.join(out_dir, f'prediction_scatter_{TARGET}.png')}")
plt.close()

print(f"\n所有结果已保存到: {out_dir}")
print("\n=== 完成 ===")

