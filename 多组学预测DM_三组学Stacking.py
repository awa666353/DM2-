import os
# 修复 Windows 下 joblib pickle 错误
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_curve, auc, roc_auc_score, 
    confusion_matrix, classification_report,
    average_precision_score, precision_recall_curve
)
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']        # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False          # 正常显示负号

import seaborn as sns
import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore')

# ================================
# 配置参数
# ================================
# 数据文件路径
PROTEIN_FILE = os.path.join("date", "蛋白质组数据v1v2v3.csv")
METABOLOMICS_FILE = os.path.join("date", "代谢组学数据v1v2v3v4.csv")
MICROBIOME_FILE = os.path.join("date", "微生物组学数据v2v3.csv")

# 固定列
FIXED_COLS = ["sampleid", "visit"]
TARGET = "DM"
COVARIATES = ["BMI", "age", "sex", "DM_med", "DM_father", "DM_mother"]

# 临床基准模型使用的协变量（用户指定）
# 模型表达式: DM ~ age + sex + BMI + hipc + smoke + alc + DM_father + DM_mother
CLINICAL_BASELINE_COVARIATES = ["age", "sex", "BMI", "hipc", "smoke", "alc", "DM_father", "DM_mother"]

# 临床+实验室强基线模型使用的协变量（Clinical-lab）
# 模型表达式: DM ~ age + sex + BMI + hipc + smoke + alc + DM_father + DM_mother + GLU + HBA1C + TG + TC + Insulin/HOMA_IR + MET + (CHD, stroke)
# 注意：Insulin 和 HOMA_IR 二选一，避免共线性
CLINICAL_LAB_COVARIATES = [
    "age", "sex", "BMI", "hipc", 
    "smoke", "alc", 
    "DM_father", "DM_mother",
    "GLU", "HBA1C", "TG", "TC", 
    "Insulin",  # 或 HOMA_IR（二选一）
    "MET",
    "CHD", "stroke"  # 可选：合并症风险信息
]

# 蛋白质特征（20个）
PROTEIN_FEATURES = [
    "p01024", "a0a0b4j1v6", "p04003", "p05546", "p35251", "a6nfn9",
    "p02760", "p08603", "q14587", "q4vnc0", "a0a0b4j1x5", "q13129",
    "p04004", "p05166", "p10643", "a6ngw2", "q15848", "q76n89",
    "q6zrv2", "p05452"
]

# 代谢组特征（11个）
METABOLOMICS_FEATURES = [
    "Creatine", "Glycine", "Citrulline", "Pyruvic.acid", "Hydroxypropionic.acid",
    "Hippuric.acid", "L_Phenylalanine", "L_Isoleucine", "X3_Hydroxybutyric.acid",
    "Octanoic.acid", "Propionylcarnitine"
]

# 微生物组特征（25个）
MICROBIOME_FEATURES = [
    "s__Escherichia_coli",
    "s__Dialister_sp_CAG_357",
    "s__Faecalibacterium_prausnitzii",
    "s__Alistipes_shahii",
    "s__Fusicatenibacter_saccharivorans",
    "s__Bacteroides_cellulosilyticus",
    "s__Bifidobacterium_adolescentis",
    "s__Prevotella_copri",
    "s__Parasutterella_excrementihominis",
    "s__Collinsella_aerofaciens",
    "s__Streptococcus_vestibularis",
    "s__Neisseria_flavescens",
    "s__Blautia_obeum",
    "s__Firmicutes_bacterium_CAG_83",
    "s__Anaerostipes_hadrus",
    "s__Bacteroides_coprocola",
    "s__Proteobacteria_bacterium_CAG_139",
    "s__Streptococcus_parasanguinis",
    "s__Bacteroides_salyersiae",
    "s__Bacteroides_xylanisolvens",
    "s__Clostridium_citroniae",
    "s__Enorma_massiliensis",
    "s__Anaeromassilibacillus_sp_An250",
    "s__Streptococcus_sp_A12",
    "s__Agathobaculum_butyriciproducens"
]

# 模型参数
N_FOLDS = 5
RANDOM_STATE = 42

# ================================
# 1. 读取数据
# ================================
print("=" * 80)
print("多组学疾病预测模型（三组学Stacking）")
print("=" * 80)

print("\n=== 读取数据 ===")
df_protein = pd.read_csv(PROTEIN_FILE)
df_protein.columns = df_protein.columns.str.strip()

df_metab = pd.read_csv(METABOLOMICS_FILE)
df_metab.columns = df_metab.columns.str.strip()

df_microbe = pd.read_csv(MICROBIOME_FILE)
df_microbe.columns = df_microbe.columns.str.strip()

print(f"蛋白质组: {df_protein.shape}")
print(f"代谢组: {df_metab.shape}")
print(f"微生物组: {df_microbe.shape}")

# ================================
# 2. 检查目标变量和协变量
# ================================
print("\n=== 检查数据完整性 ===")

if TARGET not in df_protein.columns:
    raise ValueError(f"目标变量 '{TARGET}' 不在蛋白质组数据中！")

available_covs = [c for c in COVARIATES if c in df_protein.columns]
missing_covs = [c for c in COVARIATES if c not in df_protein.columns]

print(f"协变量检查:")
print(f"  可用协变量: {len(available_covs)}/{len(COVARIATES)}")
if len(available_covs) > 0:
    print(f"    {available_covs}")
if len(missing_covs) > 0:
    print(f"  ⚠️  缺失协变量: {missing_covs}")

# ================================
# 3. 先取共同sampleid+visit交集
# ================================
print("\n=== 计算共同键交集 ===")
common_keys = df_protein[FIXED_COLS].copy()
common_keys = common_keys.merge(df_metab[FIXED_COLS], on=FIXED_COLS, how="inner")
common_keys = common_keys.merge(df_microbe[FIXED_COLS], on=FIXED_COLS, how="inner")

print(f"共同键数量: {len(common_keys)}")

# 只保留共同键对应的数据
df_protein = df_protein.merge(common_keys, on=FIXED_COLS, how="inner")
df_metab = df_metab.merge(common_keys, on=FIXED_COLS, how="inner")
df_microbe = df_microbe.merge(common_keys, on=FIXED_COLS, how="inner")

print(f"交集后 - 蛋白质组: {len(df_protein)}, 代谢组: {len(df_metab)}, 微生物组: {len(df_microbe)}")

# ================================
# 4. 合并数据
# ================================
print("\n=== 合并数据 ===")

# 从蛋白质组提取必要的列
protein_cols = FIXED_COLS + [TARGET] + available_covs + PROTEIN_FEATURES
protein_cols = [c for c in protein_cols if c in df_protein.columns]
df_protein_subset = df_protein[protein_cols].copy()

# 合并：以蛋白质组为主表
df = df_protein_subset.merge(
    df_metab,
    on=FIXED_COLS,
    how="inner",
    suffixes=("", "_metab")
)

df = df.merge(
    df_microbe,
    on=FIXED_COLS,
    how="inner",
    suffixes=("", "_micro")
)

print(f"合并后数据: {df.shape}")
print(f"  独立个体数: {df[FIXED_COLS[0]].nunique()}")

# ================================
# 5. 准备结局和特征
# ================================
print("\n=== 准备结局和特征 ===")

# 处理结局变量
df["y"] = pd.to_numeric(df[TARGET], errors="coerce")
df["y"] = (df["y"] >= 1).astype(int)
df = df[df["y"].notna()].copy()

print(f"结局变量分布: 0={sum(df['y']==0)}, 1={sum(df['y']==1)}")
print(f"阳性率: {df['y'].mean():.3f}")

if df["y"].nunique() < 2:
    raise ValueError("DM 只有单一类别，无法建模。")

# 检查特征可用性
available_protein_feats = [c for c in PROTEIN_FEATURES if c in df.columns]

# 如果预定义的蛋白质特征不存在，自动识别（从a0a075b6i0开始）
if len(available_protein_feats) == 0:
    print("  预定义的蛋白质特征不存在，自动识别...")
    if "a0a075b6i0" in df.columns:
        all_cols_list = df.columns.tolist()
        start_idx = all_cols_list.index("a0a075b6i0")
        all_protein_cols = all_cols_list[start_idx:]
        available_protein_feats = [c for c in all_protein_cols 
                                  if c not in FIXED_COLS + [TARGET] + COVARIATES + METABOLOMICS_FEATURES]
        available_protein_feats = [c for c in available_protein_feats 
                                  if not c.endswith("_metab") and not c.endswith("_micro")]
        print(f"    自动识别到 {len(available_protein_feats)} 个蛋白质特征")

available_metab_feats = [c for c in METABOLOMICS_FEATURES if c in df.columns]

# 如果预定义的代谢组特征不存在，自动识别（visit之后、sex之前）
if len(available_metab_feats) == 0:
    print("  预定义的代谢组特征不存在，自动识别...")
    if "visit" in df.columns and "sex" in df.columns:
        all_cols_list = df.columns.tolist()
        visit_idx = all_cols_list.index("visit")
        sex_idx = all_cols_list.index("sex")
        all_metab_cols = all_cols_list[visit_idx + 1:sex_idx]
        available_metab_feats = [c for c in all_metab_cols 
                                if c not in FIXED_COLS + [TARGET] + COVARIATES]
        available_metab_feats = [c for c in available_metab_feats 
                                if not c.endswith("_metab") and not c.endswith("_micro")]
        print(f"    自动识别到 {len(available_metab_feats)} 个代谢组特征")

# 微生物组特征：使用预定义列表，如果不存在则自动识别
available_microbe_feats = [c for c in MICROBIOME_FEATURES if c in df.columns]

if len(available_microbe_feats) == 0:
    print("  预定义的微生物组特征不存在，自动识别...")
    all_fixed_and_features = FIXED_COLS + [TARGET] + COVARIATES + available_protein_feats + available_metab_feats
    all_microbe_cols = [c for c in df.columns if c not in all_fixed_and_features]
    available_microbe_feats = [c for c in all_microbe_cols 
                              if not c.endswith("_metab") and not c.endswith("_micro")]
    print(f"    自动识别到 {len(available_microbe_feats)} 个微生物组特征")

print(f"\n特征数量:")
print(f"  蛋白质特征: {len(available_protein_feats)}")
print(f"  代谢组特征: {len(available_metab_feats)}")
print(f"  微生物组特征: {len(available_microbe_feats)}")
print(f"  协变量: {len(available_covs)}")

if len(available_protein_feats) == 0:
    raise ValueError("没有可用的蛋白质特征！")
if len(available_metab_feats) == 0:
    print("⚠️  警告: 没有可用的代谢组特征，将跳过代谢组模型")
if len(available_microbe_feats) == 0:
    print("⚠️  警告: 没有可用的微生物组特征，将跳过微生物组模型")

# ================================
# 6. 预处理函数
# ================================
def preprocess_features(train_df, test_df, feature_cols, covariate_cols=None):
    """预处理特征：缺失值填补、标准化、one-hot编码"""
    all_cols = feature_cols.copy()
    if covariate_cols:
        all_cols = covariate_cols + feature_cols
    
    Xtr = train_df[all_cols].copy()
    Xte = test_df[all_cols].copy()
    
    # 数值特征：用训练集中位数填补
    num_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(Xtr[c])]
    
    for col in num_cols:
        med = np.nanmedian(Xtr[col])
        if np.isnan(med):
            med = 0.0
        Xtr[col] = Xtr[col].fillna(med)
        Xte[col] = Xte[col].fillna(med)
    
    # 分类特征：用训练集众数填补
    cat_cols = [c for c in all_cols if c not in num_cols]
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
# 7. LightGBM训练函数（带验证集检查）
# ================================
def train_lgb_classifier(X_tr, y_tr, X_va, y_va, params, name="model"):
    """训练LightGBM分类模型，检查验证集是否为空"""
    if X_va.shape[0] == 0:
        print(f"    ⚠️  {name}: 验证集为空，跳过训练")
        return None
    
    if X_va.shape[0] < 5:
        print(f"    ⚠️  {name}: 验证集样本数太少({X_va.shape[0]})，跳过训练")
        return None
    
    if len(np.unique(y_va)) < 2:
        print(f"    ⚠️  {name}: 验证集只有单一类别，跳过训练")
        return None
    
    if np.any(np.isnan(X_va)) or np.any(np.isinf(X_va)):
        print(f"    ⚠️  {name}: 验证集包含NaN或Inf值，跳过训练")
        return None
    
    try:
        # 确保 params 中包含 metric
        if "metric" not in params:
            params["metric"] = "auc" if params.get("objective") == "binary" else "rmse"
        
        dtr = lgb.Dataset(X_tr, label=y_tr)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        
        # 确保 valid_sets, valid_names 和 metric 都存在（避免 early stopping 错误）
        model = lgb.train(
            params,
            train_set=dtr,
            valid_sets=[dva],
            valid_names=["valid"],
            num_boost_round=1000,
            callbacks=[lgb.log_evaluation(100)]
        )
        return model
    except Exception as e:
        print(f"    ⚠️  {name}: 训练失败 ({str(e)[:100]})")
        return None


# ================================
# 8. 评估函数
# ================================
def evaluate_classification(y_true, y_pred_proba, threshold=0.5):
    """评估分类模型性能"""
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    auc_score = roc_auc_score(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    
    return {
        "AUC": auc_score,
        "PR_AUC": pr_auc,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Accuracy": accuracy,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn
    }


# ================================
# 9. GroupKFold交叉验证
# ================================
print("\n" + "=" * 80)
print("开始GroupKFold交叉验证")
print("=" * 80)

gkf = GroupKFold(n_splits=N_FOLDS)
y_all = df["y"].values
groups_all = df[FIXED_COLS[0]].values  # sampleid

# 存储交叉验证结果
cv_results = {
    "clinical": {"preds": [], "y_true": [], "models": []},
    "clinical_lab": {"preds": [], "y_true": [], "models": []},
    "protein": {"preds": [], "y_true": [], "models": []},
    "metabolomics": {"preds": [], "y_true": [], "models": []},
    "microbiome": {"preds": [], "y_true": [], "models": []}
}

# 存储out-of-fold预测（用于stacking训练）
oof_preds = {
    "clinical": np.zeros(len(df)),
    "clinical_lab": np.zeros(len(df)),
    "protein": np.zeros(len(df)),
    "metabolomics": np.zeros(len(df)),
    "microbiome": np.zeros(len(df))
}

print(f"\n进行 {N_FOLDS} 折分组交叉验证...")

for fold, (train_idx, val_idx) in enumerate(gkf.split(df, y_all, groups_all)):
    print(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
    
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    
    y_train = train_df["y"].values
    y_val = val_df["y"].values
    
    print(f"  训练集: {len(train_df)} 样本, {train_df[FIXED_COLS[0]].nunique()} 个个体")
    print(f"  验证集: {len(val_df)} 样本, {val_df[FIXED_COLS[0]].nunique()} 个个体")
    
    # ================================
    # 9.0 临床基准模型：Logistic Regression (L2)
    # 模型表达式: DM ~ age + sex + BMI + hipc + smoke + alc + DM_father + DM_mother
    # ================================
    print("  训练临床基准模型 (Logistic Regression L2)...")
    print("    模型表达式: DM ~ age + sex + BMI + hipc + smoke + alc + DM_father + DM_mother")
    
    # 提取临床协变量
    clinical_baseline_feats = [c for c in CLINICAL_BASELINE_COVARIATES if c in train_df.columns]
    if len(clinical_baseline_feats) == 0:
        print("    ⚠️  警告: 未找到任何临床基准协变量，跳过临床基准模型")
    else:
        print(f"    使用的协变量: {clinical_baseline_feats}")
        
        # 使用训练集统计填补缺失值
        X_clinical_train = train_df[clinical_baseline_feats].copy()
        X_clinical_val = val_df[clinical_baseline_feats].copy()
        
        # 填补缺失值
        for col in clinical_baseline_feats:
            if X_clinical_train[col].isna().sum() > 0 or X_clinical_val[col].isna().sum() > 0:
                if pd.api.types.is_numeric_dtype(X_clinical_train[col]):
                    # 数值型：用训练集中位数填补
                    fill_value = X_clinical_train[col].median()
                    if pd.isna(fill_value):
                        fill_value = 0.0
                else:
                    # 分类型：用训练集众数填补
                    mode_val = X_clinical_train[col].mode()[0] if len(X_clinical_train[col].mode()) > 0 else 0
                    fill_value = mode_val
                
                X_clinical_train[col].fillna(fill_value, inplace=True)
                X_clinical_val[col].fillna(fill_value, inplace=True)
        
        # 标准化
        scaler_clinical = StandardScaler()
        X_clinical_train_scaled = scaler_clinical.fit_transform(X_clinical_train)
        X_clinical_val_scaled = scaler_clinical.transform(X_clinical_val)
        
        # 训练模型
        clinical_model = LogisticRegression(
            penalty='l2',
            C=1.0,
            max_iter=1000,
            random_state=RANDOM_STATE
        )
        clinical_model.fit(X_clinical_train_scaled, y_train)
        prob_clinical_val = clinical_model.predict_proba(X_clinical_val_scaled)[:, 1]
        
        oof_preds["clinical"][val_idx] = prob_clinical_val
        cv_results["clinical"]["preds"].extend(prob_clinical_val)
        cv_results["clinical"]["y_true"].extend(y_val)
        cv_results["clinical"]["models"].append(clinical_model)
    
    # ================================
    # 9.0.5 临床+实验室强基线模型：Logistic Regression (L2)
    # 模型表达式: DM ~ age + sex + BMI + hipc + smoke + alc + DM_father + DM_mother + GLU + HBA1C + TG + TC + Insulin/HOMA_IR + MET + (CHD, stroke)
    # ================================
    print("  训练临床+实验室强基线模型 (Clinical-lab, Logistic Regression L2)...")
    
    # 提取临床+实验室协变量
    clinical_lab_feats = []
    for c in CLINICAL_LAB_COVARIATES:
        if c in train_df.columns:
            clinical_lab_feats.append(c)
    
    # 处理 Insulin 和 HOMA_IR 二选一（避免共线性）
    if "Insulin" in clinical_lab_feats and "HOMA_IR" in clinical_lab_feats:
        # 如果两者都存在，优先使用 HOMA_IR（通常更稳定）
        if "HOMA_IR" in train_df.columns and train_df["HOMA_IR"].notna().sum() > train_df["Insulin"].notna().sum():
            clinical_lab_feats.remove("Insulin")
            print("    使用 HOMA_IR 而非 Insulin（避免共线性）")
        else:
            clinical_lab_feats.remove("HOMA_IR")
            print("    使用 Insulin 而非 HOMA_IR（避免共线性）")
    
    if len(clinical_lab_feats) == 0:
        print("    ⚠️  警告: 未找到任何临床+实验室协变量，跳过临床+实验室模型")
    else:
        print(f"    使用的协变量: {clinical_lab_feats}")
        print(f"    模型表达式: DM ~ {' + '.join(clinical_lab_feats)}")
        
        # 使用训练集统计填补缺失值
        X_clinical_lab_train = train_df[clinical_lab_feats].copy()
        X_clinical_lab_val = val_df[clinical_lab_feats].copy()
        
        # 填补缺失值
        for col in clinical_lab_feats:
            if X_clinical_lab_train[col].isna().sum() > 0 or X_clinical_lab_val[col].isna().sum() > 0:
                if pd.api.types.is_numeric_dtype(X_clinical_lab_train[col]):
                    # 数值型：用训练集中位数填补
                    fill_value = X_clinical_lab_train[col].median()
                    if pd.isna(fill_value):
                        fill_value = 0.0
                else:
                    # 分类型：用训练集众数填补
                    mode_val = X_clinical_lab_train[col].mode()[0] if len(X_clinical_lab_train[col].mode()) > 0 else 0
                    fill_value = mode_val
                
                X_clinical_lab_train[col].fillna(fill_value, inplace=True)
                X_clinical_lab_val[col].fillna(fill_value, inplace=True)
        
        # 标准化
        scaler_clinical_lab = StandardScaler()
        X_clinical_lab_train_scaled = scaler_clinical_lab.fit_transform(X_clinical_lab_train)
        X_clinical_lab_val_scaled = scaler_clinical_lab.transform(X_clinical_lab_val)
        
        # 训练模型
        clinical_lab_model = LogisticRegression(
            penalty='l2',
            C=1.0,
            max_iter=1000,
            random_state=RANDOM_STATE
        )
        clinical_lab_model.fit(X_clinical_lab_train_scaled, y_train)
        prob_clinical_lab_val = clinical_lab_model.predict_proba(X_clinical_lab_val_scaled)[:, 1]
        
        oof_preds["clinical_lab"][val_idx] = prob_clinical_lab_val
        cv_results["clinical_lab"]["preds"].extend(prob_clinical_lab_val)
        cv_results["clinical_lab"]["y_true"].extend(y_val)
        cv_results["clinical_lab"]["models"].append(clinical_lab_model)
    
    # ================================
    # 9.1 蛋白质模型：Logistic Regression (L2)
    # ================================
    print("  训练蛋白质模型 (Logistic Regression L2)...")
    X_protein_train, X_protein_val, protein_feat_names, protein_scaler = preprocess_features(
        train_df, val_df, available_protein_feats, covariate_cols=available_covs
    )
    
    protein_model = LogisticRegression(
        penalty='l2',
        C=1.0,
        max_iter=1000,
        random_state=RANDOM_STATE
    )
    protein_model.fit(X_protein_train, y_train)
    prob_protein_val = protein_model.predict_proba(X_protein_val)[:, 1]
    
    oof_preds["protein"][val_idx] = prob_protein_val
    cv_results["protein"]["preds"].extend(prob_protein_val)
    cv_results["protein"]["y_true"].extend(y_val)
    cv_results["protein"]["models"].append(protein_model)
    
    # ================================
    # 9.2 代谢组模型：LASSO/ElasticNet（自动调参）
    # ================================
    if len(available_metab_feats) > 0:
        print("  训练代谢组模型 (ElasticNet自动调参)...")
        X_metab_train, X_metab_val, metab_feat_names, metab_scaler = preprocess_features(
            train_df, val_df, available_metab_feats, covariate_cols=available_covs
        )
        
        # 使用LogisticRegression with ElasticNet penalty (saga solver支持elasticnet)
        # 定义参数网格
        param_grid = {
            'C': [0.01, 0.1, 1.0, 10.0],
            'l1_ratio': [0.1, 0.5, 0.7, 0.9, 1.0]  # 1.0 = LASSO, 0.5 = ElasticNet
        }
        
        # 使用GridSearchCV自动调参
        metab_base = LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            max_iter=1000,
            random_state=RANDOM_STATE
        )
        
        # 使用3折交叉验证选择最优参数（在训练集内部）
        # 设置 n_jobs=1 避免 Windows 下 pickle 错误
        metab_grid = GridSearchCV(
            metab_base,
            param_grid,
            cv=3,
            scoring='roc_auc',
            n_jobs=1
        )
        
        metab_grid.fit(X_metab_train, y_train)
        metab_model = metab_grid.best_estimator_
        prob_metab_val = metab_model.predict_proba(X_metab_val)[:, 1]
        
        print(f"    最优参数: C={metab_grid.best_params_['C']:.3f}, l1_ratio={metab_grid.best_params_['l1_ratio']:.3f}")
        
        oof_preds["metabolomics"][val_idx] = prob_metab_val
        cv_results["metabolomics"]["preds"].extend(prob_metab_val)
        cv_results["metabolomics"]["y_true"].extend(y_val)
        cv_results["metabolomics"]["models"].append(metab_model)
    else:
        print("  ⚠️  跳过代谢组模型（无可用特征）")
    
    # ================================
    # 9.3 微生物组模型：LightGBM
    # ================================
    if len(available_microbe_feats) > 0:
        print("  训练微生物组模型 (LightGBM)...")
        X_microbe_train, X_microbe_val, microbe_feat_names, microbe_scaler = preprocess_features(
            train_df, val_df, available_microbe_feats, covariate_cols=available_covs
        )
        
        # 计算类别权重
        n_pos = (y_train == 1).sum()
        n_neg = (y_train == 0).sum()
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
        
        microbe_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.03,
            "min_data_in_leaf": 30,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "scale_pos_weight": scale_pos_weight,
            "verbosity": -1,
            "random_state": RANDOM_STATE
        }
        
        microbe_model = train_lgb_classifier(
            X_microbe_train, y_train,
            X_microbe_val, y_val,
            microbe_params,
            name="microbe_LGB"
        )
        
        # Fallback机制
        if microbe_model is None:
            prob_microbe_val = np.full(len(y_val), y_train.mean())
        else:
            prob_microbe_val = microbe_model.predict(X_microbe_val)
        
        oof_preds["microbiome"][val_idx] = prob_microbe_val
        cv_results["microbiome"]["preds"].extend(prob_microbe_val)
        cv_results["microbiome"]["y_true"].extend(y_val)
        cv_results["microbiome"]["models"].append(microbe_model)
    else:
        print("  ⚠️  跳过微生物组模型（无可用特征）")

# ================================
# 10. 评估单组学模型
# ================================
print("\n" + "=" * 80)
print("单组学模型交叉验证结果")
print("=" * 80)

model_results = []

for model_name in ["clinical", "clinical_lab", "protein", "metabolomics", "microbiome"]:
    if len(cv_results[model_name]["preds"]) == 0:
        continue
    
    y_true = np.array(cv_results[model_name]["y_true"])
    y_pred_proba = np.array(cv_results[model_name]["preds"])
    
    metrics = evaluate_classification(y_true, y_pred_proba)
    
    model_results.append({
        "模型": model_name,
        "AUC": metrics["AUC"],
        "PR_AUC": metrics["PR_AUC"],
        "敏感性": metrics["Sensitivity"],
        "特异性": metrics["Specificity"],
        "准确率": metrics["Accuracy"]
    })
    
    print(f"\n{model_name.upper()} 模型:")
    print(f"  AUC: {metrics['AUC']:.3f}")
    print(f"  PR-AUC: {metrics['PR_AUC']:.3f}")
    print(f"  敏感性: {metrics['Sensitivity']:.3f}")
    print(f"  特异性: {metrics['Specificity']:.3f}")
    print(f"  准确率: {metrics['Accuracy']:.3f}")

# ================================
# 11. Stacking融合模型
# ================================
print("\n" + "=" * 80)
print("Stacking融合模型")
print("=" * 80)

# 收集所有可用的预测概率（不包括clinical，因为它是基准模型）
stack_features = []
stack_names = []

if len(cv_results["protein"]["preds"]) > 0:
    stack_features.append(oof_preds["protein"])
    stack_names.append("protein")

if len(cv_results["metabolomics"]["preds"]) > 0:
    stack_features.append(oof_preds["metabolomics"])
    stack_names.append("metabolomics")

if len(cv_results["microbiome"]["preds"]) > 0:
    stack_features.append(oof_preds["microbiome"])
    stack_names.append("microbiome")

if len(stack_features) == 0:
    raise ValueError("所有组学模型都失败，无法进行Stacking融合")

# 构建meta-features
stack_X = np.column_stack(stack_features)

# Meta-model: Logistic Regression
meta_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
meta_model.fit(stack_X, y_all)

prob_stacking = meta_model.predict_proba(stack_X)[:, 1]

# 评估Stacking模型
stacking_metrics = evaluate_classification(y_all, prob_stacking)

print(f"\nStacking融合模型:")
print(f"  AUC: {stacking_metrics['AUC']:.3f}")
print(f"  PR-AUC: {stacking_metrics['PR_AUC']:.3f}")
print(f"  敏感性: {stacking_metrics['Sensitivity']:.3f}")
print(f"  特异性: {stacking_metrics['Specificity']:.3f}")
print(f"  准确率: {stacking_metrics['Accuracy']:.3f}")

print(f"\nMeta-model系数（各组学贡献度）:")
for i, name in enumerate(stack_names):
    print(f"  {name}: {meta_model.coef_[0][i]:.3f}")

# ================================
# 12. 特征重要性
# ================================
print("\n" + "=" * 80)
print("特征重要性")
print("=" * 80)

# 使用最后一个fold的模型获取特征重要性
last_fold_idx = N_FOLDS - 1

# 蛋白质特征重要性（回归系数）
if len(cv_results["protein"]["models"]) > 0:
    protein_model = cv_results["protein"]["models"][last_fold_idx]
    protein_importance = pd.DataFrame({
        "feature": protein_feat_names,
        "coefficient": protein_model.coef_[0]
    }).sort_values("coefficient", key=abs, ascending=False)
    
    print(f"\n蛋白质特征重要性 (前10个):")
    print(protein_importance.head(10).to_string(index=False))

# 代谢组特征重要性
if len(cv_results["metabolomics"]["models"]) > 0:
    metab_model = cv_results["metabolomics"]["models"][last_fold_idx]
    if hasattr(metab_model, 'coef_'):
        metab_importance = pd.DataFrame({
            "feature": metab_feat_names,
            "coefficient": metab_model.coef_[0]
        }).sort_values("coefficient", key=abs, ascending=False)
        
        print(f"\n代谢组特征重要性 (前10个):")
        print(metab_importance.head(10).to_string(index=False))

# 微生物组特征重要性（LightGBM）
if len(cv_results["microbiome"]["models"]) > 0 and cv_results["microbiome"]["models"][last_fold_idx] is not None:
    microbe_model = cv_results["microbiome"]["models"][last_fold_idx]
    microbe_importance = pd.DataFrame({
        "feature": microbe_feat_names,
        "importance": microbe_model.feature_importance(importance_type='gain')
    }).sort_values("importance", ascending=False)
    
    print(f"\n微生物组特征重要性 (前10个):")
    print(microbe_importance.head(10).to_string(index=False))

# ================================
# 13. 绘制双面板ROC/PRC曲线（论文级质量）
# ================================
print("\n" + "=" * 80)
print("绘制双面板ROC/PRC曲线")
print("=" * 80)

# 创建双面板图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# 定义模型顺序和颜色（论文级配色）
model_order = ["clinical", "clinical_lab", "protein", "metabolomics", "microbiome", "stacking"]
model_names = ["Clinical Baseline", "Clinical-Lab", "Proteomics", "Metabolomics", "Microbiome", "Stacking"]
colors = ['#1f77b4', '#4a90e2', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
linewidths = [2.5, 2.5, 2.5, 2.5, 2.5, 3.0]  # Stacking稍粗

# ========== 左图：ROC曲线 ==========
for i, model_key in enumerate(model_order):
    if model_key == "stacking":
        y_pred = prob_stacking
        model_display_name = model_names[i]
    else:
        if len(cv_results[model_key]["preds"]) > 0:
            y_pred = oof_preds[model_key]
            model_display_name = model_names[i]
        else:
            continue
    
    fpr, tpr, _ = roc_curve(y_all, y_pred)
    auc_score = auc(fpr, tpr)
    ax1.plot(fpr, tpr, color=colors[i], lw=linewidths[i], 
            label=f'{model_display_name} (AUC = {auc_score:.3f})')

# 随机基线
ax1.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', 
        label='Random (AUC = 0.500)', alpha=0.7)

ax1.set_xlim([0.0, 1.0])
ax1.set_ylim([0.0, 1.05])
ax1.set_xlabel('False Positive Rate', fontsize=13, fontweight='bold')
ax1.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
ax1.set_title('ROC Curves', fontsize=14, fontweight='bold', pad=10)
ax1.legend(loc="lower right", fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# ========== 右图：PRC曲线 ==========
baseline_prevalence = y_all.mean()

for i, model_key in enumerate(model_order):
    if model_key == "stacking":
        y_pred = prob_stacking
        model_display_name = model_names[i]
    else:
        if len(cv_results[model_key]["preds"]) > 0:
            y_pred = oof_preds[model_key]
            model_display_name = model_names[i]
        else:
            continue
    
    precision, recall, _ = precision_recall_curve(y_all, y_pred)
    auprc_score = average_precision_score(y_all, y_pred)
    ax2.plot(recall, precision, color=colors[i], lw=linewidths[i],
            label=f'{model_display_name} (AUPRC = {auprc_score:.3f})')

# 基线（prevalence）
ax2.axhline(y=baseline_prevalence, color='gray', lw=1.5, linestyle='--',
          label=f'Baseline (AUPRC = {baseline_prevalence:.3f})', alpha=0.7)

ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel('Recall', fontsize=13, fontweight='bold')
ax2.set_ylabel('Precision', fontsize=13, fontweight='bold')
ax2.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold', pad=10)
ax2.legend(loc="lower left", fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# 整体布局
plt.tight_layout()
plt.show()

# ================================
# 14. 保存结果
# ================================
print("\n" + "=" * 80)
print("保存结果")
print("=" * 80)

out_dir = os.path.join(os.getcwd(), "DM_三组学Stacking_results")
os.makedirs(out_dir, exist_ok=True)

# 保存预测结果
pred_results = df[FIXED_COLS + [TARGET]].copy()
pred_results.rename(columns={TARGET: "y_true"}, inplace=True)
if len(cv_results["clinical"]["preds"]) > 0:
    pred_results["prob_clinical"] = oof_preds["clinical"]
if len(cv_results["clinical_lab"]["preds"]) > 0:
    pred_results["prob_clinical_lab"] = oof_preds["clinical_lab"]
pred_results["prob_protein"] = oof_preds["protein"]
if len(cv_results["metabolomics"]["preds"]) > 0:
    pred_results["prob_metabolomics"] = oof_preds["metabolomics"]
if len(cv_results["microbiome"]["preds"]) > 0:
    pred_results["prob_microbiome"] = oof_preds["microbiome"]
pred_results["prob_stacking"] = prob_stacking
pred_results["pred_stacking"] = (prob_stacking >= 0.5).astype(int)

pred_results.to_csv(os.path.join(out_dir, "predictions_cv.csv"), index=False, encoding='utf-8-sig')
print(f"✓ 预测结果已保存: predictions_cv.csv")

# 保存模型性能汇总
model_results.append({
    "模型": "Stacking融合",
    "AUC": stacking_metrics["AUC"],
    "PR_AUC": stacking_metrics["PR_AUC"],
    "敏感性": stacking_metrics["Sensitivity"],
    "特异性": stacking_metrics["Specificity"],
    "准确率": stacking_metrics["Accuracy"]
})

results_df = pd.DataFrame(model_results)
results_df.to_csv(os.path.join(out_dir, "model_performance_summary.csv"), index=False, encoding='utf-8-sig')
print(f"✓ 模型性能汇总已保存: model_performance_summary.csv")

# 保存Meta-model权重
meta_weights_df = pd.DataFrame({
    "组学": stack_names,
    "权重": meta_model.coef_[0]
})
meta_weights_df.to_csv(os.path.join(out_dir, "meta_model_weights.csv"), index=False, encoding='utf-8-sig')
print(f"✓ Meta-model权重已保存: meta_model_weights.csv")

# 保存特征重要性
if len(cv_results["protein"]["models"]) > 0:
    protein_importance.to_csv(os.path.join(out_dir, "protein_feature_importance.csv"), 
                             index=False, encoding='utf-8-sig')
    print(f"✓ 蛋白质特征重要性已保存")

if len(cv_results["metabolomics"]["models"]) > 0:
    metab_importance.to_csv(os.path.join(out_dir, "metabolomics_feature_importance.csv"), 
                            index=False, encoding='utf-8-sig')
    print(f"✓ 代谢组特征重要性已保存")

if len(cv_results["microbiome"]["models"]) > 0 and cv_results["microbiome"]["models"][last_fold_idx] is not None:
    microbe_importance.to_csv(os.path.join(out_dir, "microbiome_feature_importance.csv"), 
                             index=False, encoding='utf-8-sig')
    print(f"✓ 微生物组特征重要性已保存")

# 保存双面板ROC/PRC曲线图
plt.savefig(os.path.join(out_dir, "ROC_PRC_combined.png"), dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ 双面板ROC/PRC曲线图已保存: ROC_PRC_combined.png")

print(f"\n所有结果已保存到: {out_dir}")
print("\n=== 完成 ===")

