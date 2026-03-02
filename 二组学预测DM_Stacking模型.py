import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt
import lightgbm as lgb

# ▼▼▼ 文件路径（使用相对路径）▼▼▼
protein_file = os.path.join("date", "蛋白质组数据v1v2v3.csv")
microbe_file = os.path.join("date", "微生物组学数据v2v3.csv")

# ================================
# 1. 定义两个组学筛选特征
# ================================
proteins = [
    "p01024", "a0a0b4j1v6", "p04003", "p05546", "p35251", "a6nfn9",
    "p02760", "p08603", "q14587", "q4vnc0", "a0a0b4j1x5", "q13129",
    "p04004", "p05166", "p10643", "a6ngw2", "q15848", "q76n89",
    "q6zrv2", "p05452"
]

metabolomics_features = [
    "s__Alistipes_putredinis", "s__Bacteroides_vulgatus",
    "s__Clostridium_clostridioforme", "s__Coprococcus_comes",
    "s__Flavonifractor_plautii", "s__Gemmiger_formicilis",
    "s__Megasphaera_elsdenii", "s__Ruminococcus_torques",
    "s__Akkermansia_muciniphila", "s__Alistipes_indistinctus",
    "s__Alistipes_shahii", "s__Anaerostipes_hadrus",
    "s__Anaerotruncus_colihominis", "s__Bacteroides_cellulosilyticus",
    "s__Bacteroides_finegoldii"
]

covariates = ["BMI", "age", "sex", "DM_med", "DM_father", "DM_mother"]

# ================================
# 2. 读入两个表
# ================================
print("=== 读取数据 ===")
protein_df = pd.read_csv(protein_file)
microbe_df = pd.read_csv(microbe_file)

# 检查列名一致性（去除前后空格）
protein_df.columns = protein_df.columns.str.strip()
microbe_df.columns = microbe_df.columns.str.strip()

print(f"蛋白质数据: {protein_df.shape}")
print(f"微生物数据: {microbe_df.shape}")

# ================================
# 3. merge，确保使用 sampleid + visit 对齐
# ================================
print("\n=== 合并数据 ===")
merged = pd.merge(
    protein_df,
    microbe_df,
    on=["sampleid", "visit"],
    how="inner"  # 只保留两个表都有的样本
)

print(f"合并后样本数: {merged.shape}")

# ================================
# 4. 处理结局变量和特征
# ================================
# 结局变量转为 0/1
merged["DM"] = pd.to_numeric(merged["DM"], errors="coerce")
merged["y"] = (merged["DM"] >= 1).astype(int)

# 删除结局缺失的样本
merged = merged[merged["y"].notna()].copy()

# 保留我们要的列
required_cols = ["sampleid", "visit", "y"] + covariates + proteins + metabolomics_features
available_cols = [c for c in required_cols if c in merged.columns]

data = merged[available_cols].copy()

# 检查特征可用性
available_proteins = [c for c in proteins if c in data.columns]
available_microbes = [c for c in metabolomics_features if c in data.columns]
available_covs = [c for c in covariates if c in data.columns]

print(f"\n可用特征:")
print(f"  蛋白质特征: {len(available_proteins)}/{len(proteins)}")
print(f"  微生物特征: {len(available_microbes)}/{len(metabolomics_features)}")
print(f"  协变量: {len(available_covs)}/{len(covariates)}")

if len(available_proteins) == 0:
    raise ValueError("没有可用的蛋白质特征！")
if len(available_microbes) == 0:
    raise ValueError("没有可用的微生物特征！")

# 缺失值处理：对数值特征用中位数填补，分类特征用众数填补
for col in available_proteins + available_microbes + available_covs:
    if pd.api.types.is_numeric_dtype(data[col]):
        data[col] = data[col].fillna(data[col].median())
    else:
        data[col] = data[col].fillna(data[col].mode()[0] if len(data[col].mode()) > 0 else "Missing")

print(f"最终用于建模的样本数: {len(data)}")
print(f"结局分布: 0={sum(data['y']==0)}, 1={sum(data['y']==1)}")

# ================================
# 5. 切分训练/测试（按 sampleid 分组，避免数据泄露）
# ================================
print("\n=== 数据切分 ===")

# 使用 GroupShuffleSplit 按 sampleid 分组切分
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(data, groups=data["sampleid"]))

train_data = data.iloc[train_idx].copy()
test_data = data.iloc[test_idx].copy()

print(f"训练集: {len(train_data)} 样本, {train_data['sampleid'].nunique()} 个独立个体")
print(f"测试集: {len(test_data)} 样本, {test_data['sampleid'].nunique()} 个独立个体")
print(f"训练集结局分布: 0={sum(train_data['y']==0)}, 1={sum(train_data['y']==1)}")
print(f"测试集结局分布: 0={sum(test_data['y']==0)}, 1={sum(test_data['y']==1)}")

# 准备特征和目标
X_protein_train = train_data[available_proteins + available_covs]
X_protein_test = test_data[available_proteins + available_covs]

X_microbe_train = train_data[available_microbes + available_covs]
X_microbe_test = test_data[available_microbes + available_covs]

y_train = train_data["y"].values
y_test = test_data["y"].values

# ================================
# 6. 蛋白模型：Logistic Regression
# ================================
print("\n=== 训练蛋白质模型 ===")
scaler = StandardScaler()
X_train_p_scaled = scaler.fit_transform(X_protein_train)
X_test_p_scaled = scaler.transform(X_protein_test)

logit = LogisticRegression(max_iter=1000, random_state=42)
logit.fit(X_train_p_scaled, y_train)
protein_prob_train = logit.predict_proba(X_train_p_scaled)[:, 1]
protein_prob_test = logit.predict_proba(X_test_p_scaled)[:, 1]

auc_protein_train = roc_auc_score(y_train, protein_prob_train)
auc_protein_test = roc_auc_score(y_test, protein_prob_test)
print(f"蛋白质 Logistic - 训练集 AUC = {auc_protein_train:.3f}, 测试集 AUC = {auc_protein_test:.3f}")

# ================================
# 7. 微生物模型：LightGBM
# ================================
print("\n=== 训练微生物模型 ===")

# 计算类别权重
n_pos = (y_train == 1).sum()
n_neg = (y_train == 0).sum()
scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

lgb_model = lgb.LGBMClassifier(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    verbosity=-1
)

lgb_model.fit(
    X_microbe_train, y_train,
    eval_set=[(X_microbe_test, y_test)],
    callbacks=[lgb.early_stopping(50, verbose=False)]
)

microbe_prob_train = lgb_model.predict_proba(X_microbe_train)[:, 1]
microbe_prob_test = lgb_model.predict_proba(X_microbe_test)[:, 1]

auc_microbe_train = roc_auc_score(y_train, microbe_prob_train)
auc_microbe_test = roc_auc_score(y_test, microbe_prob_test)
print(f"微生物 LightGBM - 训练集 AUC = {auc_microbe_train:.3f}, 测试集 AUC = {auc_microbe_test:.3f}")

# ================================
# 8. Stacking：使用训练集的预测概率训练 meta-model
# ================================
print("\n=== 训练 Stacking 综合模型 ===")

# 使用训练集的预测概率作为 meta-features（重要：避免数据泄露）
stack_train_X = np.vstack([
    protein_prob_train,
    microbe_prob_train
]).T

# 使用 5 折交叉验证获取更稳健的 meta-features（可选，这里简化）
# 也可以直接用训练集上的预测概率
meta = LogisticRegression(random_state=42)
meta.fit(stack_train_X, y_train)

# 在测试集上评估
stack_test_X = np.vstack([
    protein_prob_test,
    microbe_prob_test
]).T

stack_prob_test = meta.predict_proba(stack_test_X)[:, 1]
auc_stacking_test = roc_auc_score(y_test, stack_prob_test)

print(f"Stacking 综合模型 - 测试集 AUC = {auc_stacking_test:.3f}")

# ================================
# 9. 绘制 ROC 曲线
# ================================
print("\n=== 绘制 ROC 曲线 ===")

fpr_protein, tpr_protein, _ = roc_curve(y_test, protein_prob_test)
fpr_microbe, tpr_microbe, _ = roc_curve(y_test, microbe_prob_test)
fpr_stacking, tpr_stacking, _ = roc_curve(y_test, stack_prob_test)

plt.figure(figsize=(8, 6))
plt.plot(fpr_protein, tpr_protein, linewidth=2, 
         label=f"蛋白质模型 (AUC={auc_protein_test:.3f})")
plt.plot(fpr_microbe, tpr_microbe, linewidth=2,
         label=f"微生物模型 (AUC={auc_microbe_test:.3f})")
plt.plot(fpr_stacking, tpr_stacking, linewidth=2,
         label=f"Stacking综合模型 (AUC={auc_stacking_test:.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("多组学预测DM - ROC曲线对比（测试集）")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ================================
# 10. 保存结果
# ================================
print("\n=== 保存结果 ===")
out_dir = os.path.join(os.getcwd(), "Stacking_DM_results")
os.makedirs(out_dir, exist_ok=True)

# 保存测试集预测结果
pred_results = test_data[["sampleid", "visit", "y"]].copy()
pred_results["protein_prob"] = protein_prob_test
pred_results["microbe_prob"] = microbe_prob_test
pred_results["stacking_prob"] = stack_prob_test

pred_results.to_csv(os.path.join(out_dir, "pred_test_results.csv"), index=False)
print(f"预测结果已保存: {os.path.join(out_dir, 'pred_test_results.csv')}")

# 保存 AUC 汇总
auc_summary = pd.DataFrame({
    "模型": ["蛋白质模型", "微生物模型", "Stacking综合模型"],
    "测试集AUC": [auc_protein_test, auc_microbe_test, auc_stacking_test],
    "训练集AUC": [auc_protein_train, auc_microbe_train, np.nan]
})
auc_summary.to_csv(os.path.join(out_dir, "AUC_summary.csv"), index=False)
print(f"AUC汇总已保存: {os.path.join(out_dir, 'AUC_summary.csv')}")

# 保存 ROC 图
plt.savefig(os.path.join(out_dir, "ROC_curves.png"), dpi=300)
print(f"ROC曲线图已保存: {os.path.join(out_dir, 'ROC_curves.png')}")

print(f"\n所有结果已保存到: {out_dir}")
print("\n=== 完成 ===")
print(f"\n模型性能对比（测试集）:")
print(auc_summary.to_string(index=False))

