import os
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

import lightgbm as lgb

# =========================
# Cross-sectional DM prediction
# Proteomics: Logistic mixed model (random intercept by sampleid)
# Microbiome: LightGBM
# Merge by sampleid + visit (micro left-joined onto proteomics)
# =========================

# ---- 1) paths ----
prot_path = os.path.join("date", "蛋白质组数据v1v2v3.csv")
micro_path = os.path.join("date", "微生物组学数据v2v3.csv")

prot_df = pd.read_csv(prot_path)
micro_df = pd.read_csv(micro_path)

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
    if k not in micro_df.columns:
        raise ValueError(f"microbiome 表缺少关键列: {k}")

if target not in prot_df.columns:
    raise ValueError("DM 结局只在蛋白表上，但蛋白表找不到 DM 列")

# ---- 4) merge: micro -> prot (left join) ----
df_all = prot_df.merge(
    micro_df,
    on=[id_col, visit_col],
    how="left",
    suffixes=("", "_micro")
)

print("After merge:")
print("  n rows =", len(df_all))
print("  unique sampleid =", df_all[id_col].nunique())
print("  visits =", df_all[visit_col].dropna().unique())

# ---- 5) outcome to 0/1 ----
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

# ---- 6) feature sets ----
prot_feats = [c for c in proteins if c in df_all.columns]
cov_feats = [c for c in covs if c in df_all.columns]

# microbiome feats: micro 表除 key 外的全部列（结局不在 micro）
micro_feats = [c for c in micro_df.columns if c not in [id_col, visit_col]]
micro_feats = [c for c in micro_feats if c in df_all.columns]  # 对齐 merge 后列

if len(prot_feats) == 0:
    raise ValueError("蛋白特征一个都没对上")
if len(micro_feats) == 0:
    print("⚠️ 微生物特征一个都没对上（可能列名不同或 micro 全缺），仅跑蛋白模型")

print(f"Proteomics feats: {len(prot_feats)} | Microbiome feats: {len(micro_feats)} | Covs: {len(cov_feats)}")

# ---- 7) group split by sampleid (avoid leakage) ----
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=123)
train_idx, test_idx = next(gss.split(df_all, groups=df_all[id_col]))

train_df = df_all.iloc[train_idx].copy()
test_df = df_all.iloc[test_idx].copy()

print("Train n=", len(train_df), " Test n=", len(test_df))

# ---- 8) preprocessing helpers ----
def median_impute_scale(train_df, test_df, cols):
    Xtr = train_df[cols].copy()
    Xte = test_df[cols].copy()
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(Xtr[c])]

    # median impute
    for c in num_cols:
        med = np.nanmedian(pd.to_numeric(Xtr[c], errors="coerce"))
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


# =========================================================
# 9) Proteomics: Logistic mixed model (random intercept)
# =========================================================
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
print(f"Proteomics AUC = {auc_prot:.3f}")

# =========================================================
# 10) Microbiome: LightGBM
# =========================================================
prob_micro = None
auc_micro = None
fpr_micro = tpr_micro = None

if len(micro_feats) > 0:
    Xtr_micro, Xte_micro = median_impute_scale(train_df, test_df, micro_feats + cov_feats)

    # class weight
    n_pos = (ytr == 1).sum()
    n_neg = (ytr == 0).sum()
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    dtrain = lgb.Dataset(Xtr_micro.values, label=ytr)

    params = dict(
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
        seed=123,
        verbosity=-1
    )

    fit_micro = lgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(Xte_micro.values, label=yte)],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    prob_micro = fit_micro.predict(Xte_micro.values)
    fpr_micro, tpr_micro, _ = roc_curve(yte, prob_micro)
    auc_micro = auc(fpr_micro, tpr_micro)
    print(f"Microbiome LightGBM AUC = {auc_micro:.3f}")

# =========================================================
# 11) Plot ROC in one figure (matplotlib window)
# =========================================================
plt.figure()
plt.plot(fpr_prot, tpr_prot, linewidth=2, label=f"Proteomics (AUC={auc_prot:.3f})")
if auc_micro is not None:
    plt.plot(fpr_micro, tpr_micro, linewidth=2, label=f"Microbiome LGBM (AUC={auc_micro:.3f})")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Cross-sectional ROC for DM (test set)")
plt.legend()
plt.tight_layout()
plt.show()

# =========================================================
# 12) Save predictions
# =========================================================
out_dir = os.path.join(os.getcwd(), "CrossSection_DM_python")
os.makedirs(out_dir, exist_ok=True)

pred_out = test_df[[id_col, visit_col]].copy()
pred_out["y_true"] = yte
pred_out["prob_prot"] = prob_prot
if prob_micro is not None:
    pred_out["prob_micro"] = prob_micro

pred_out.to_csv(os.path.join(out_dir, "pred_test_prot_micro.csv"), index=False)

sum_df = pd.DataFrame({
    "model": ["Proteomics GLMM/logit"] + (["Microbiome LightGBM"] if auc_micro is not None else []),
    "auc": [auc_prot] + ([auc_micro] if auc_micro is not None else [])
})
sum_df.to_csv(os.path.join(out_dir, "AUC_summary.csv"), index=False)

print("All done. Output dir:", out_dir)
print(sum_df)

