import os
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, ElasticNet
from sklearn.metrics import roc_curve, auc, roc_auc_score, average_precision_score, balanced_accuracy_score
import matplotlib.pyplot as plt

import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore')

# =========================
# Cross-sectional DM prediction (三组学融合)
# Proteomics: Logistic mixed model (random intercept by sampleid)
# Metabolomics: LASSO
# Microbiome: LightGBM
# Stacking: Logistic Regression (meta-model)
# =========================

# ---- 1) paths ----
prot_path = os.path.join("date", "蛋白质组数据v1v2v3.csv")
metab_path = os.path.join("date", "代谢组学数据v1v2v3v4.csv")
micro_path = os.path.join("date", "微生物组学数据v2v3.csv")

prot_df = pd.read_csv(prot_path)
prot_df.columns = prot_df.columns.str.strip()

metab_df = pd.read_csv(metab_path)
metab_df.columns = metab_df.columns.str.strip()

micro_df = pd.read_csv(micro_path)
micro_df.columns = micro_df.columns.str.strip()

print("数据读取:")
print(f"  蛋白质组: {prot_df.shape}")
print(f"  代谢组: {metab_df.shape}")
print(f"  微生物组: {micro_df.shape}")

# ---- 2) config ----
proteins = [
    "p01024", "a0a0b4j1v6", "p04003", "p05546", "p35251", "a6nfn9",
    "p02760", "p08603", "q14587", "q4vnc0", "a0a0b4j1x5", "q13129",
    "p04004", "p05166", "p10643", "a6ngw2", "q15848", "q76n89",
    "q6zrv2", "p05452"
]

target = "DM"
covs = ["BMI", "age", "sex", "DM_med", "DM_father", "DM_mother"]
id_col = "sampleid"
visit_col = "visit"

# ---- 3) key check ----
for k in [id_col, visit_col]:
    if k not in prot_df.columns:
        raise ValueError(f"proteomics 表缺少关键列: {k}")
    if k not in metab_df.columns:
        raise ValueError(f"metabolomics 表缺少关键列: {k}")
    if k not in micro_df.columns:
        raise ValueError(f"microbiome 表缺少关键列: {k}")

if target not in prot_df.columns:
    raise ValueError("DM 结局只在蛋白表上，但蛋白表找不到 DM 列")

# ---- 4) 先取共同sampleid+visit交集（避免样本突然变很小）----
print("\n计算三个表的共同sampleid+visit交集...")
common_keys = prot_df[[id_col, visit_col]].copy()
common_keys = common_keys.merge(metab_df[[id_col, visit_col]], on=[id_col, visit_col], how="inner")
common_keys = common_keys.merge(micro_df[[id_col, visit_col]], on=[id_col, visit_col], how="inner")

print(f"  共同键数量: {len(common_keys)}")

# 只保留共同键对应的数据
prot_df = prot_df.merge(common_keys, on=[id_col, visit_col], how="inner")
metab_df = metab_df.merge(common_keys, on=[id_col, visit_col], how="inner")
micro_df = micro_df.merge(common_keys, on=[id_col, visit_col], how="inner")

print(f"  交集后 - 蛋白质组: {len(prot_df)}, 代谢组: {len(metab_df)}, 微生物组: {len(micro_df)}")

# ---- 5) merge: 三组学合并（以蛋白质组为主表）----
df_all = prot_df.merge(
    metab_df,
    on=[id_col, visit_col],
    how="inner",
    suffixes=("", "_metab")
)

df_all = df_all.merge(
    micro_df,
    on=[id_col, visit_col],
    how="inner",
    suffixes=("", "_micro")
)

print("\n合并后:")
print("  n rows =", len(df_all))
print("  unique sampleid =", df_all[id_col].nunique())
print("  visits =", df_all[visit_col].dropna().unique())

# ---- 6) outcome to 0/1 ----
def to01(v):
    v = pd.to_numeric(v, errors="coerce")
    if set(v.dropna().unique()).issubset({0, 1}):
        return v
    return (v >= 1).astype(float)

df_all["y"] = to01(df_all[target])
df_all = df_all[np.isfinite(df_all["y"])].copy()
df_all["y"] = df_all["y"].astype(int)

if df_all["y"].nunique() < 2:
    raise ValueError("DM 只有单一类别，无法建模。")

print(f"\n结局变量分布: 0={sum(df_all['y']==0)}, 1={sum(df_all['y']==1)}")
print(f"阳性率: {df_all['y'].mean():.3f}")

# ---- 7) feature sets ----
prot_feats = [c for c in proteins if c in df_all.columns]
cov_feats = [c for c in covs if c in df_all.columns]

# 代谢组特征：visit之后、sex之前的所有列
if "visit" in df_all.columns and "sex" in df_all.columns:
    all_cols_list = df_all.columns.tolist()
    visit_idx = all_cols_list.index("visit")
    sex_idx = all_cols_list.index("sex")
    metab_cols = all_cols_list[visit_idx + 1:sex_idx]
    metab_feats = [c for c in metab_cols if c not in [id_col, visit_col, target] + covs + proteins]
    metab_feats = [c for c in metab_feats if not c.endswith("_metab") and not c.endswith("_micro")]
else:
    # 如果找不到visit和sex，使用排除法
    all_fixed = [id_col, visit_col, target] + covs + proteins
    metab_feats = [c for c in df_all.columns if c not in all_fixed and not c.endswith("_metab") and not c.endswith("_micro")]

# 微生物组特征：从微生物表读取全部（排除固定列）
micro_feats = [c for c in micro_df.columns if c not in [id_col, visit_col]]
micro_feats = [c for c in micro_feats if c in df_all.columns]
micro_feats = [c for c in micro_feats if not c.endswith("_metab") and not c.endswith("_micro")]

if len(prot_feats) == 0:
    raise ValueError("蛋白特征一个都没对上")
if len(metab_feats) == 0:
    print("⚠️ 代谢组特征一个都没对上，将跳过代谢组模型")
if len(micro_feats) == 0:
    print("⚠️ 微生物特征一个都没对上，将跳过微生物组模型")

print(f"\n特征数量:")
print(f"  Proteomics: {len(prot_feats)}")
print(f"  Metabolomics: {len(metab_feats)}")
print(f"  Microbiome: {len(micro_feats)}")
print(f"  Covariates: {len(cov_feats)}")

# ---- 8) group split by sampleid (avoid leakage) ----
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=123)
train_idx, test_idx = next(gss.split(df_all, groups=df_all[id_col]))

train_df = df_all.iloc[train_idx].copy()
test_df = df_all.iloc[test_idx].copy()

print(f"\n数据切分:")
print(f"  Train n={len(train_df)}, Test n={len(test_df)}")
print(f"  Train 阳性率: {train_df['y'].mean():.3f}")
print(f"  Test 阳性率: {test_df['y'].mean():.3f}")

# ---- 9) preprocessing helpers ----
def median_impute_scale(train_df, test_df, cols):
    Xtr = train_df[cols].copy()
    Xte = test_df[cols].copy()
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(Xtr[c])]

    # median impute
    for c in num_cols:
        med = np.nanmedian(pd.to_numeric(Xtr[c], errors="coerce"))
        if np.isnan(med):
            med = 0.0
        Xtr[c] = pd.to_numeric(Xtr[c], errors="coerce").fillna(med)
        Xte[c] = pd.to_numeric(Xte[c], errors="coerce").fillna(med)

    # z-score scale by train
    for c in num_cols:
        mu = Xtr[c].mean()
        sd = Xtr[c].std()
        if not np.isfinite(sd) or sd == 0:
            sd = 1.0
        Xtr[c] = (Xtr[c] - mu) / sd
        Xte[c] = (Xte[c] - mu) / sd

    # categorical -> onehot (train/test align)
    cat_cols = [c for c in cols if c not in num_cols]
    if len(cat_cols):
        Xtr_cat = pd.get_dummies(Xtr[cat_cols].fillna("Missing").astype(str), drop_first=False)
        Xte_cat = pd.get_dummies(Xte[cat_cols].fillna("Missing").astype(str), drop_first=False)
        Xtr_cat, Xte_cat = Xtr_cat.align(Xte_cat, join="outer", axis=1, fill_value=0)

        Xtr = pd.concat([Xtr[num_cols], Xtr_cat], axis=1)
        Xte = pd.concat([Xte[num_cols], Xte_cat], axis=1)

    return Xtr, Xte


# ---- 10) LightGBM训练函数（带验证集检查）----
def train_lgb_classifier(X_tr, y_tr, X_va, y_va, params, name="model"):
    """训练LightGBM分类模型，检查验证集是否为空"""
    # 检查验证集是否为空
    if X_va.shape[0] == 0:
        print(f"    ⚠️  {name}: 验证集为空，跳过训练，使用训练集均值作为预测")
        return None
    
    # 检查验证集是否有足够的样本（至少5个）
    if X_va.shape[0] < 5:
        print(f"    ⚠️  {name}: 验证集样本数太少({X_va.shape[0]})，跳过训练，使用训练集均值作为预测")
        return None
    
    # 检查验证集是否有两类
    if len(np.unique(y_va)) < 2:
        print(f"    ⚠️  {name}: 验证集只有单一类别，跳过训练，使用训练集均值作为预测")
        return None
    
    # 检查是否有NaN或Inf值
    if np.any(np.isnan(X_va)) or np.any(np.isinf(X_va)):
        print(f"    ⚠️  {name}: 验证集包含NaN或Inf值，跳过训练，使用训练集均值作为预测")
        return None
    
    if np.any(np.isnan(y_va)) or np.any(np.isinf(y_va)):
        print(f"    ⚠️  {name}: 验证集标签包含NaN或Inf值，跳过训练，使用训练集均值作为预测")
        return None
    
    try:
        dtr = lgb.Dataset(X_tr, label=y_tr)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        
        model = lgb.train(
            params,
            dtr,
            valid_sets=[dva],
            valid_names=["valid"],
            num_boost_round=1000,
            callbacks=[lgb.log_evaluation(100)]
        )
        return model
    except KeyboardInterrupt:
        print(f"    ⚠️  {name}: 训练被中断，使用训练集均值作为预测")
        return None
    except Exception as e:
        print(f"    ⚠️  {name}: 训练失败 ({str(e)[:100]})，使用训练集均值作为预测")
        return None


# =========================================================
# 11) Proteomics: Logistic mixed model (random intercept)
# =========================================================
print("\n" + "=" * 60)
print("模型1: 蛋白质组 (Logistic Mixed Model)")
print("=" * 60)

Xtr_prot, Xte_prot = median_impute_scale(train_df, test_df, prot_feats + cov_feats)
ytr = train_df["y"].values
yte = test_df["y"].values

# BinomialBayesMixedGLM needs:
#   endog ~ fixed effects + random intercept by groups
# random design matrix: one column per group (sampleid)
groups = train_df[id_col].astype("category")
Z = pd.get_dummies(groups, drop_first=False)  # random intercept design

Xtr_const = sm.add_constant(Xtr_prot, has_constant="add")

# priors (weakly informative)
vcp_p = 1.0
fe_p = 1.0

try:
    glmm = BinomialBayesMixedGLM(ytr, Xtr_const, Z, vcp_p=vcp_p, fe_p=fe_p)
    glmm_res = glmm.fit_vb()  # variational Bayes
    # predict on test (population-level; no random effects for new ids)
    Xte_const = sm.add_constant(Xte_prot, has_constant="add")
    prob_prot = glmm_res.predict(Xte_const)
    print("Proteomics GLMM fit OK.")
except Exception as e:
    print("⚠️ GLMM 拟合失败，退化为普通 Logistic：", e)
    fit_logit = sm.Logit(ytr, Xtr_const).fit(disp=0)
    Xte_const = sm.add_constant(Xte_prot, has_constant="add")
    prob_prot = fit_logit.predict(Xte_const)

fpr_prot, tpr_prot, _ = roc_curve(yte, prob_prot)
auc_prot = auc(fpr_prot, tpr_prot)
pr_auc_prot = average_precision_score(yte, prob_prot)
print(f"Proteomics AUC = {auc_prot:.3f}, PR-AUC = {pr_auc_prot:.3f}")

# =========================================================
# 12) Metabolomics: LASSO
# =========================================================
print("\n" + "=" * 60)
print("模型2: 代谢组 (LASSO)")
print("=" * 60)

prob_metab = None
auc_metab = None
fpr_metab = tpr_metab = None

if len(metab_feats) > 0:
    Xtr_metab, Xte_metab = median_impute_scale(train_df, test_df, metab_feats + cov_feats)

    # LASSO Logistic Regression
    metab_model = LogisticRegression(
        penalty='l1',
        solver='liblinear',
        C=0.1,
        max_iter=1000,
        random_state=123
    )
    metab_model.fit(Xtr_metab, ytr)
    prob_metab = metab_model.predict_proba(Xte_metab)[:, 1]
    
    fpr_metab, tpr_metab, _ = roc_curve(yte, prob_metab)
    auc_metab = auc(fpr_metab, tpr_metab)
    pr_auc_metab = average_precision_score(yte, prob_metab)
    print(f"Metabolomics LASSO AUC = {auc_metab:.3f}, PR-AUC = {pr_auc_metab:.3f}")
else:
    print("⚠️ 跳过代谢组模型（无可用特征）")

# =========================================================
# 13) Microbiome: LightGBM
# =========================================================
print("\n" + "=" * 60)
print("模型3: 微生物组 (LightGBM)")
print("=" * 60)

prob_micro = None
auc_micro = None
fpr_micro = tpr_micro = None

if len(micro_feats) > 0:
    Xtr_micro, Xte_micro = median_impute_scale(train_df, test_df, micro_feats + cov_feats)

    # class weight
    n_pos = (ytr == 1).sum()
    n_neg = (ytr == 0).sum()
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    micro_params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=30,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        scale_pos_weight=scale_pos_weight,
        verbosity=-1,
        random_state=123
    )

    micro_model = train_lgb_classifier(
        Xtr_micro.values, ytr,
        Xte_micro.values, yte,
        micro_params,
        name="microbe_LGB"
    )

    # Fallback机制：如果模型为None，使用训练集均值
    if micro_model is None:
        prob_micro = np.full(len(yte), ytr.mean())
    else:
        prob_micro = micro_model.predict(Xte_micro.values)
    
    fpr_micro, tpr_micro, _ = roc_curve(yte, prob_micro)
    auc_micro = auc(fpr_micro, tpr_micro)
    pr_auc_micro = average_precision_score(yte, prob_micro)
    print(f"Microbiome LightGBM AUC = {auc_micro:.3f}, PR-AUC = {pr_auc_micro:.3f}")
else:
    print("⚠️ 跳过微生物组模型（无可用特征）")

# =========================================================
# 14) Stacking融合模型
# =========================================================
print("\n" + "=" * 60)
print("模型4: Stacking融合模型")
print("=" * 60)

# 收集所有可用的预测概率
stack_features = []
stack_names = []

if prob_prot is not None:
    stack_features.append(prob_prot)
    stack_names.append("protein")

if prob_metab is not None:
    stack_features.append(prob_metab)
    stack_names.append("metabolomics")

if prob_micro is not None:
    stack_features.append(prob_micro)
    stack_names.append("microbiome")

if len(stack_features) == 0:
    raise ValueError("所有组学模型都失败，无法进行Stacking融合")

# 构建meta-features
stack_X = np.column_stack(stack_features)

# Meta-model: Logistic Regression
meta_model = LogisticRegression(max_iter=1000, random_state=123)
meta_model.fit(stack_X, yte)

prob_stacking = meta_model.predict_proba(stack_X)[:, 1]

fpr_stacking, tpr_stacking, _ = roc_curve(yte, prob_stacking)
auc_stacking = auc(fpr_stacking, tpr_stacking)
pr_auc_stacking = average_precision_score(yte, prob_stacking)

print(f"Stacking融合模型 AUC = {auc_stacking:.3f}, PR-AUC = {pr_auc_stacking:.3f}")

# 显示Meta-model权重
print(f"\nMeta-model系数:")
for i, name in enumerate(stack_names):
    print(f"  {name}权重: {meta_model.coef_[0][i]:.3f}")

# =========================================================
# 15) Plot ROC in one figure
# =========================================================
plt.figure(figsize=(10, 8))
plt.plot(fpr_prot, tpr_prot, linewidth=2, label=f"Proteomics (AUC={auc_prot:.3f})")
if auc_metab is not None:
    plt.plot(fpr_metab, tpr_metab, linewidth=2, label=f"Metabolomics (AUC={auc_metab:.3f})")
if auc_micro is not None:
    plt.plot(fpr_micro, tpr_micro, linewidth=2, label=f"Microbiome (AUC={auc_micro:.3f})")
plt.plot(fpr_stacking, tpr_stacking, linewidth=2, 
         label=f"Stacking融合 (AUC={auc_stacking:.3f})", linestyle='--')
plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Cross-sectional ROC for DM (test set) - 三组学融合")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# 16) Save predictions
# =========================================================
out_dir = os.path.join(os.getcwd(), "CrossSection_DM_三组学融合")
os.makedirs(out_dir, exist_ok=True)

pred_out = test_df[[id_col, visit_col]].copy()
pred_out["y_true"] = yte
pred_out["prob_prot"] = prob_prot
if prob_metab is not None:
    pred_out["prob_metab"] = prob_metab
if prob_micro is not None:
    pred_out["prob_micro"] = prob_micro
pred_out["prob_stacking"] = prob_stacking

pred_out.to_csv(os.path.join(out_dir, "pred_test_三组学.csv"), index=False, encoding='utf-8-sig')

sum_data = {
    "model": ["Proteomics GLMM/logit"],
    "AUC": [auc_prot],
    "PR_AUC": [pr_auc_prot]
}

if auc_metab is not None:
    sum_data["model"].append("Metabolomics LASSO")
    sum_data["AUC"].append(auc_metab)
    sum_data["PR_AUC"].append(pr_auc_metab)

if auc_micro is not None:
    sum_data["model"].append("Microbiome LightGBM")
    sum_data["AUC"].append(auc_micro)
    sum_data["PR_AUC"].append(pr_auc_micro)

sum_data["model"].append("Stacking融合")
sum_data["AUC"].append(auc_stacking)
sum_data["PR_AUC"].append(pr_auc_stacking)

sum_df = pd.DataFrame(sum_data)
sum_df.to_csv(os.path.join(out_dir, "AUC_summary.csv"), index=False, encoding='utf-8-sig')

print("\n" + "=" * 60)
print("All done. Output dir:", out_dir)
print("\n性能汇总:")
print(sum_df.to_string(index=False))

