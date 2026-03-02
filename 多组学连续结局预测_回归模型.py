import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
import lightgbm as lgb
import matplotlib.pyplot as plt
import warnings
import pickle

warnings.filterwarnings('ignore')

# ================================
# 配置参数
# ================================
# ▼▼▼ 修改目标变量 ▼▼▼
TARGET = "HOMA_IR"  # 可选: GLU, Insulin, HbA1C, TG, TC, HOMA_IR, MET 等

# 数据文件路径
PROTEIN_FILE = r"C:\Users\HUAWEI\Desktop\多组学预测模型\date\蛋白质组数据v1v2v3.csv"
METABOLOMICS_FILE = r"C:\Users\HUAWEI\Desktop\多组学预测模型\date\代谢组学数据v1v2v3v4.csv"
MICROBIOME_FILE = r"C:\Users\HUAWEI\Desktop\多组学预测模型\date\微生物组学数据v2v3.csv"

# 协变量
COVARIATES = ["BMI", "age", "sex", "DM_med", "DM_father", "DM_mother"]

# 固定列
FIXED_COLS = ["sampleid", "visit"]

# 蛋白质特征（已筛选的10个）
PROTEIN_FEATURES = [
    "p05166", "p04217", "p02790", "p02654", "p43652",
    "q16534", "p20701", "q9y421", "q9ugm5", "q92954"
]

# 代谢组特征（已筛选的11个）
METABOLOMICS_FEATURES = [
    "Creatine", "Glycine", "Citrulline", "Pyruvic.acid", "Hydroxypropionic.acid",
    "Hippuric.acid", "L_Phenylalanine", "L_Isoleucine", "X3_Hydroxybutyric.acid",
    "Octanoic.acid", "Propionylcarnitine"
]

# 微生物组特征（已筛选的25个）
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

# 蛋白质模型选择：'lgb' 或 'lasso'
PROTEIN_MODEL_TYPE = 'lgb'  # 可选: 'lgb' 或 'lasso'

# Meta-model是否包含协变量
META_INCLUDE_COVS = True  # True: 包含协变量, False: 仅使用三个组学预测值

# ================================
# 1. 读取数据
# ================================
print("=" * 80)
print("多组学融合连续变量回归模型")
print("=" * 80)
print(f"\n目标变量: {TARGET}")
print(f"蛋白质模型类型: {PROTEIN_MODEL_TYPE}")

print("\n=== 读取数据 ===")

# 读取蛋白质组数据
df_protein = pd.read_csv(PROTEIN_FILE)
df_protein.columns = df_protein.columns.str.strip()
print(f"蛋白质组数据: {df_protein.shape}")

# 读取代谢组数据
df_metab = pd.read_csv(METABOLOMICS_FILE)
df_metab.columns = df_metab.columns.str.strip()
print(f"代谢组数据: {df_metab.shape}")

# 读取微生物组数据
df_microbe = pd.read_csv(MICROBIOME_FILE)
df_microbe.columns = df_microbe.columns.str.strip()
print(f"微生物组数据: {df_microbe.shape}")

# ================================
# 2. 检查目标变量和协变量
# ================================
print("\n=== 检查数据完整性 ===")

if TARGET not in df_protein.columns:
    available_targets = [c for c in df_protein.columns if c.upper() in 
                        ['GLU', 'INSULIN', 'HBA1C', 'TG', 'TC', 'HOMA_IR', 'MET']]
    raise ValueError(
        f"目标变量 '{TARGET}' 不在蛋白质组数据中！\n"
        f"可用变量: {available_targets if available_targets else '未找到常见结局变量'}"
    )

# 检查协变量
available_covs = [c for c in COVARIATES if c in df_protein.columns]
missing_covs = [c for c in COVARIATES if c not in df_protein.columns]

print(f"协变量检查:")
print(f"  可用协变量: {len(available_covs)}/{len(COVARIATES)}")
if len(available_covs) > 0:
    print(f"    {available_covs}")
if len(missing_covs) > 0:
    print(f"  ⚠️  缺失协变量: {missing_covs}")

# ================================
# 3. 合并数据（先取共同sampleid+visit交集）
# ================================
print("\n=== 合并数据 ===")

# 先取三个表的共同sampleid+visit交集，避免样本突然变很小
print("  计算三个表的共同sampleid+visit交集...")
common_keys = df_protein[FIXED_COLS].copy()
common_keys = common_keys.merge(df_metab[FIXED_COLS], on=FIXED_COLS, how="inner")
common_keys = common_keys.merge(df_microbe[FIXED_COLS], on=FIXED_COLS, how="inner")

print(f"  共同键数量: {len(common_keys)}")

# 只保留共同键对应的数据
df_protein = df_protein.merge(common_keys, on=FIXED_COLS, how="inner")
df_metab = df_metab.merge(common_keys, on=FIXED_COLS, how="inner")
df_microbe = df_microbe.merge(common_keys, on=FIXED_COLS, how="inner")

print(f"  交集后 - 蛋白质组: {len(df_protein)}, 代谢组: {len(df_metab)}, 微生物组: {len(df_microbe)}")

# 从蛋白质组提取必要的列
protein_cols = FIXED_COLS + [TARGET] + available_covs + PROTEIN_FEATURES
protein_cols = [c for c in protein_cols if c in df_protein.columns]
df_protein_subset = df_protein[protein_cols].copy()

# 合并：以蛋白质组为主表（现在应该都是inner join了）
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
    suffixes=("", "_microbe")
)

print(f"合并后数据: {df.shape}")
print(f"  原始蛋白质组样本数: {len(df_protein_subset)}")
print(f"  合并后样本数: {len(df)}")

# ================================
# 4. 准备特征和结局
# ================================
print("\n=== 准备特征和结局 ===")

# 处理结局变量
df["y"] = pd.to_numeric(df[TARGET], errors="coerce")

# 统计缺失情况
total_samples = len(df)
missing_target = df["y"].isna().sum()
missing_rate = missing_target / total_samples * 100

print(f"结局变量 '{TARGET}' 缺失情况:")
print(f"  总样本数: {total_samples}")
print(f"  缺失样本数: {missing_target}")
print(f"  缺失率: {missing_rate:.2f}%")

if missing_target == total_samples:
    raise ValueError(f"目标变量 '{TARGET}' 全部为缺失值！无法建模。")

# 删除结局变量缺失的样本
df = df[df["y"].notna()].copy()
valid_samples = len(df)

print(f"  保留有效样本数: {valid_samples}")

# 结局变量统计
y_all = df["y"].values
print(f"\n结局变量统计:")
print(f"  均值: {y_all.mean():.3f} ± {y_all.std():.3f}")
print(f"  范围: [{y_all.min():.3f}, {y_all.max():.3f}]")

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
                                  if not c.endswith("_metab") and not c.endswith("_microbe")]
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
                                if not c.endswith("_metab") and not c.endswith("_microbe")]
        print(f"    自动识别到 {len(available_metab_feats)} 个代谢组特征")

# 微生物组特征：使用预定义列表，如果不存在则自动识别
available_microbe_feats = [c for c in MICROBIOME_FEATURES if c in df.columns]

# 如果预定义的微生物组特征不存在，自动识别（从剩余列中）
if len(available_microbe_feats) == 0:
    print("  预定义的微生物组特征不存在，自动识别...")
    all_fixed_and_features = FIXED_COLS + [TARGET] + COVARIATES + available_protein_feats + available_metab_feats
    all_microbe_cols = [c for c in df.columns if c not in all_fixed_and_features]
    # 进一步排除可能的重复列（带后缀的）
    all_microbe_cols = [c for c in all_microbe_cols if not c.endswith("_metab") and not c.endswith("_microbe")]
    available_microbe_feats = all_microbe_cols
    print(f"    自动识别到 {len(available_microbe_feats)} 个微生物组特征")
else:
    print(f"  使用预定义的微生物组特征: {len(available_microbe_feats)}/{len(MICROBIOME_FEATURES)} 个存在")

microbe_feat_cols = available_microbe_feats

print(f"\n特征检查:")
print(f"  蛋白质特征: {len(available_protein_feats)} 个")
if len(available_protein_feats) <= 20:
    print(f"    特征列表: {available_protein_feats}")
else:
    print(f"    前10个: {available_protein_feats[:10]}")
print(f"  代谢组特征: {len(available_metab_feats)} 个")
if len(available_metab_feats) <= 20:
    print(f"    特征列表: {available_metab_feats}")
else:
    print(f"    前10个: {available_metab_feats[:10]}")
print(f"  微生物组特征: {len(microbe_feat_cols)} 个")
if len(microbe_feat_cols) <= 20:
    print(f"    特征列表: {microbe_feat_cols}")
else:
    print(f"    前10个: {microbe_feat_cols[:10]}...")

if len(available_protein_feats) == 0:
    raise ValueError("没有可用的蛋白质特征！请检查数据。")
if len(available_metab_feats) == 0:
    raise ValueError("没有可用的代谢组特征！请检查数据。")
if len(microbe_feat_cols) == 0:
    raise ValueError("没有可用的微生物组特征！请检查数据。")

# 按sampleid分组
if "sampleid" not in df.columns:
    raise ValueError("数据必须包含 'sampleid' 列用于分组交叉验证！")

groups = df["sampleid"].values
unique_groups = len(np.unique(groups))
print(f"\n分组信息:")
print(f"  独立个体数: {unique_groups}")
print(f"  平均每人样本数: {len(df) / unique_groups:.2f}")

# ================================
# 5. 预处理函数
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
# 6. LightGBM训练函数（带验证集检查）
# ================================
def train_lgb_regressor(X_tr, y_tr, X_va, y_va, params, name="model"):
    """训练LightGBM回归模型，检查验证集是否为空"""
    # 检查验证集是否为空
    if X_va.shape[0] == 0:
        print(f"    ⚠️  {name}: 验证集为空，跳过训练，使用训练集均值作为预测")
        return None
    
    # 检查验证集是否有足够的样本（至少5个）
    if X_va.shape[0] < 5:
        print(f"    ⚠️  {name}: 验证集样本数太少({X_va.shape[0]})，跳过训练，使用训练集均值作为预测")
        return None
    
    # 检查验证集是否有方差
    if len(np.unique(y_va)) < 2:
        print(f"    ⚠️  {name}: 验证集无方差，跳过训练，使用训练集均值作为预测")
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
        
        # 减少训练轮数，避免训练时间过长
        model = lgb.train(
            params,
            dtr,
            valid_sets=[dva],
            valid_names=["valid"],
            num_boost_round=1000,  # 从10000减少到1000
            callbacks=[lgb.log_evaluation(100)]  # 每100轮输出一次
        )
        return model
    except KeyboardInterrupt:
        print(f"    ⚠️  {name}: 训练被中断，使用训练集均值作为预测")
        return None
    except Exception as e:
        print(f"    ⚠️  {name}: 训练失败 ({str(e)[:100]})，使用训练集均值作为预测")
        return None


# ================================
# 7. 评估函数
# ================================
def evaluate_regression(y_true, y_pred):
    """评估回归模型性能"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    pearson_r, _ = pearsonr(y_true, y_pred)
    
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Pearson_r": pearson_r
    }


# ================================
# 7. 分组交叉验证
# ================================
print("\n" + "=" * 80)
print("开始分组交叉验证")
print("=" * 80)

gkf = GroupKFold(n_splits=N_FOLDS)
y_all = df["y"].values
groups_all = df["sampleid"].values

# 存储交叉验证结果
cv_results = {
    "protein": {"preds": [], "y_true": []},
    "metabolomics": {"preds": [], "y_true": []},
    "microbiome": {"preds": [], "y_true": []},
    "stacking": {"preds": [], "y_true": []}
}

# 存储out-of-fold预测（用于stacking训练）
oof_preds = {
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
    
    # ================================
    # 7.1 蛋白质模型
    # ================================
    print("  训练蛋白质模型...")
    X_protein_train, X_protein_val, protein_feat_names, protein_scaler = preprocess_features(
        train_df, val_df, available_protein_feats, covariate_cols=available_covs
    )
    
    if PROTEIN_MODEL_TYPE == 'lgb':
        # LightGBM回归
        protein_params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbosity": -1,
            "random_state": RANDOM_STATE
        }
        
        protein_model = train_lgb_regressor(
            X_protein_train, y_train,
            X_protein_val, y_val,
            protein_params,
            name="protein_LGB"
        )
        
        # Fallback机制：如果模型为None，使用训练集均值
        if protein_model is None:
            pred_protein_val = np.full(len(y_val), y_train.mean())
        else:
            pred_protein_val = protein_model.predict(X_protein_val)
    else:
        # LASSO回归
        protein_model = ElasticNet(alpha=0.1, l1_ratio=1.0, max_iter=2000, random_state=RANDOM_STATE)
        protein_model.fit(X_protein_train, y_train)
        pred_protein_val = protein_model.predict(X_protein_val)
    
    oof_preds["protein"][val_idx] = pred_protein_val
    cv_results["protein"]["preds"].extend(pred_protein_val)
    cv_results["protein"]["y_true"].extend(y_val)
    
    # ================================
    # 7.2 代谢组模型（LASSO）
    # ================================
    print("  训练代谢组模型...")
    X_metab_train, X_metab_val, metab_feat_names, metab_scaler = preprocess_features(
        train_df, val_df, available_metab_feats, covariate_cols=available_covs
    )
    
    metab_model = ElasticNet(alpha=0.1, l1_ratio=1.0, max_iter=2000, random_state=RANDOM_STATE)
    metab_model.fit(X_metab_train, y_train)
    pred_metab_val = metab_model.predict(X_metab_val)
    
    oof_preds["metabolomics"][val_idx] = pred_metab_val
    cv_results["metabolomics"]["preds"].extend(pred_metab_val)
    cv_results["metabolomics"]["y_true"].extend(y_val)
    
    # ================================
    # 7.3 微生物组模型（LGB）
    # ================================
    print("  训练微生物组模型...")
    X_microbe_train, X_microbe_val, microbe_feat_names, microbe_scaler = preprocess_features(
        train_df, val_df, microbe_feat_cols, covariate_cols=available_covs
    )
    
    microbe_params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "random_state": RANDOM_STATE
    }
    
    microbe_model = train_lgb_regressor(
        X_microbe_train, y_train,
        X_microbe_val, y_val,
        microbe_params,
        name="microbe_LGB"
    )
    
    # Fallback机制：如果模型为None，使用训练集均值
    if microbe_model is None:
        pred_microbe_val = np.full(len(y_val), y_train.mean())
    else:
        pred_microbe_val = microbe_model.predict(X_microbe_val)
    
    oof_preds["microbiome"][val_idx] = pred_microbe_val
    cv_results["microbiome"]["preds"].extend(pred_microbe_val)
    cv_results["microbiome"]["y_true"].extend(y_val)
    
    # ================================
    # 7.4 Stacking Meta-model（在训练集上训练）
    # ================================
    print("  训练Stacking Meta-model...")
    
    # 使用训练集的out-of-fold预测作为meta-features
    oof_protein_train = oof_preds["protein"][train_idx]
    oof_metab_train = oof_preds["metabolomics"][train_idx]
    oof_microbe_train = oof_preds["microbiome"][train_idx]
    
    # 构建meta-features
    if META_INCLUDE_COVS and len(available_covs) > 0:
        X_meta_train, X_meta_val, _, _ = preprocess_features(
            train_df, val_df, [], covariate_cols=available_covs
        )
        meta_train_X = np.column_stack([
            oof_protein_train, oof_metab_train, oof_microbe_train, X_meta_train
        ])
        meta_val_X = np.column_stack([
            pred_protein_val, pred_metab_val, pred_microbe_val, X_meta_val
        ])
    else:
        meta_train_X = np.column_stack([
            oof_protein_train, oof_metab_train, oof_microbe_train
        ])
        meta_val_X = np.column_stack([
            pred_protein_val, pred_metab_val, pred_microbe_val
        ])
    
    # Meta-model: 线性回归
    meta_model = LinearRegression()
    meta_model.fit(meta_train_X, y_train)
    pred_stacking_val = meta_model.predict(meta_val_X)
    
    cv_results["stacking"]["preds"].extend(pred_stacking_val)
    cv_results["stacking"]["y_true"].extend(y_val)

# ================================
# 8. 评估结果
# ================================
print("\n" + "=" * 80)
print("交叉验证结果汇总")
print("=" * 80)

results_summary = []

for model_name in ["protein", "metabolomics", "microbiome", "stacking"]:
    y_true = np.array(cv_results[model_name]["y_true"])
    y_pred = np.array(cv_results[model_name]["preds"])
    
    metrics = evaluate_regression(y_true, y_pred)
    
    results_summary.append({
        "模型": model_name,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "Pearson_r": metrics["Pearson_r"]
    })
    
    print(f"\n{model_name.upper()} 模型:")
    print(f"  MAE: {metrics['MAE']:.3f}")
    print(f"  RMSE: {metrics['RMSE']:.3f}")
    print(f"  R²: {metrics['R2']:.3f}")
    print(f"  Pearson r: {metrics['Pearson_r']:.3f}")

results_df = pd.DataFrame(results_summary)

# ================================
# 9. 训练最终模型（使用全部数据）
# ================================
print("\n" + "=" * 80)
print("训练最终模型（使用全部数据）")
print("=" * 80)

# 准备全部数据
X_protein_all, _, _, protein_scaler_final = preprocess_features(
    df, df, available_protein_feats, covariate_cols=available_covs
)
X_metab_all, _, _, metab_scaler_final = preprocess_features(
    df, df, available_metab_feats, covariate_cols=available_covs
)
X_microbe_all, _, _, microbe_scaler_final = preprocess_features(
    df, df, microbe_feat_cols, covariate_cols=available_covs
)

# 训练最终模型
print("\n训练最终蛋白质模型...")
if PROTEIN_MODEL_TYPE == 'lgb':
    dtrain = lgb.Dataset(X_protein_all, label=y_all)
    params_protein = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "random_state": RANDOM_STATE
    }
    protein_model_final = lgb.train(
        params_protein,
        dtrain,
        num_boost_round=1000
        # 最终模型不使用early_stopping，因为没有验证集
    )
    pred_protein_all = protein_model_final.predict(X_protein_all)
else:
    protein_model_final = ElasticNet(alpha=0.1, l1_ratio=1.0, max_iter=2000, random_state=RANDOM_STATE)
    protein_model_final.fit(X_protein_all, y_all)
    pred_protein_all = protein_model_final.predict(X_protein_all)

print("训练最终代谢组模型...")
metab_model_final = ElasticNet(alpha=0.1, l1_ratio=1.0, max_iter=2000, random_state=RANDOM_STATE)
metab_model_final.fit(X_metab_all, y_all)
pred_metab_all = metab_model_final.predict(X_metab_all)

print("训练最终微生物组模型...")
# 对于最终模型，创建一个小的验证集用于early stopping（如果样本足够）
if len(y_all) > 100:
    # 使用最后10%作为验证集
    split_idx = int(len(y_all) * 0.9)
    X_microbe_train_final = X_microbe_all[:split_idx]
    X_microbe_val_final = X_microbe_all[split_idx:]
    y_train_final = y_all[:split_idx]
    y_val_final = y_all[split_idx:]
    
    params_microbe = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "random_state": RANDOM_STATE
    }
    
    microbe_model_final = train_lgb_regressor(
        X_microbe_train_final, y_train_final,
        X_microbe_val_final, y_val_final,
        params_microbe,
        name="microbe_LGB_final"
    )
    
    if microbe_model_final is None:
        pred_microbe_all = np.full(len(y_all), y_train_final.mean())
    else:
        pred_microbe_all = microbe_model_final.predict(X_microbe_all)
else:
    # 样本太少，直接训练不使用验证集
    dtrain = lgb.Dataset(X_microbe_all, label=y_all)
    params_microbe = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "random_state": RANDOM_STATE
    }
    microbe_model_final = lgb.train(
        params_microbe,
        dtrain,
        num_boost_round=1000
    )
    pred_microbe_all = microbe_model_final.predict(X_microbe_all)

# 预测值已在上面获取

# 训练最终Meta-model
print("训练最终Stacking Meta-model...")
if META_INCLUDE_COVS and len(available_covs) > 0:
    X_meta_all, _, _, _ = preprocess_features(df, df, [], covariate_cols=available_covs)
    meta_X_all = np.column_stack([pred_protein_all, pred_metab_all, pred_microbe_all, X_meta_all])
else:
    meta_X_all = np.column_stack([pred_protein_all, pred_metab_all, pred_microbe_all])

meta_model_final = LinearRegression()
meta_model_final.fit(meta_X_all, y_all)

# 获取Meta-model系数
if META_INCLUDE_COVS and len(available_covs) > 0:
    n_covs = X_meta_all.shape[1]
    protein_weight = meta_model_final.coef_[0]
    metab_weight = meta_model_final.coef_[1]
    microbe_weight = meta_model_final.coef_[2]
    cov_weights = meta_model_final.coef_[3:]
else:
    protein_weight = meta_model_final.coef_[0]
    metab_weight = meta_model_final.coef_[1]
    microbe_weight = meta_model_final.coef_[2]

print("\n" + "=" * 80)
print("Meta-model 权重")
print("=" * 80)
print(f"蛋白质权重: {protein_weight:.3f}")
print(f"代谢组权重: {metab_weight:.3f}")
print(f"微生物组权重: {microbe_weight:.3f}")
if META_INCLUDE_COVS and len(available_covs) > 0:
    print(f"协变量权重: {cov_weights}")

# ================================
# 10. 保存结果
# ================================
print("\n" + "=" * 80)
print("保存结果")
print("=" * 80)

out_dir = os.path.join(os.getcwd(), f"Multiomics_Regression_{TARGET}_results")
os.makedirs(out_dir, exist_ok=True)

# 保存性能汇总
results_df.to_csv(os.path.join(out_dir, "cv_performance_summary.csv"), index=False, encoding='utf-8-sig')
print(f"✓ 性能汇总已保存: cv_performance_summary.csv")

# 保存预测结果
pred_results = df[FIXED_COLS + [TARGET]].copy()
pred_results.rename(columns={TARGET: "y_true"}, inplace=True)
pred_results["pred_protein"] = pred_protein_all
pred_results["pred_metabolomics"] = pred_metab_all
pred_results["pred_microbiome"] = pred_microbe_all
pred_results["pred_stacking"] = meta_model_final.predict(meta_X_all)

pred_results.to_csv(os.path.join(out_dir, "predictions.csv"), index=False, encoding='utf-8-sig')
print(f"✓ 预测结果已保存: predictions.csv")

# 保存Meta-model权重
meta_weights_df = pd.DataFrame({
    "组学": ["蛋白质", "代谢组", "微生物组"],
    "权重": [protein_weight, metab_weight, microbe_weight]
})
meta_weights_df.to_csv(os.path.join(out_dir, "meta_model_weights.csv"), index=False, encoding='utf-8-sig')
print(f"✓ Meta-model权重已保存: meta_model_weights.csv")

# 保存模型（可选）
model_dir = os.path.join(out_dir, "models")
os.makedirs(model_dir, exist_ok=True)

if PROTEIN_MODEL_TYPE == 'lgb':
    protein_model_final.save_model(os.path.join(model_dir, "protein_model.txt"))
else:
    with open(os.path.join(model_dir, "protein_model.pkl"), 'wb') as f:
        pickle.dump(protein_model_final, f)

with open(os.path.join(model_dir, "metab_model.pkl"), 'wb') as f:
    pickle.dump(metab_model_final, f)

microbe_model_final.save_model(os.path.join(model_dir, "microbe_model.txt"))

with open(os.path.join(model_dir, "meta_model.pkl"), 'wb') as f:
    pickle.dump(meta_model_final, f)

print(f"✓ 模型已保存到: {model_dir}")

# 绘制预测散点图
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

model_names = ["protein", "metabolomics", "microbiome", "stacking"]
model_labels = ["蛋白质模型", "代谢组模型", "微生物组模型", "Stacking融合模型"]

for idx, (model_name, model_label) in enumerate(zip(model_names, model_labels)):
    y_true = np.array(cv_results[model_name]["y_true"])
    y_pred = np.array(cv_results[model_name]["preds"])
    
    axes[idx].scatter(y_true, y_pred, alpha=0.6)
    axes[idx].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[idx].set_xlabel("真实值")
    axes[idx].set_ylabel("预测值")
    
    metrics = evaluate_regression(y_true, y_pred)
    axes[idx].set_title(f"{model_label}\nR²={metrics['R2']:.3f}, Pearson r={metrics['Pearson_r']:.3f}")
    axes[idx].grid(alpha=0.3)

plt.suptitle(f"{TARGET} 预测结果对比（交叉验证）", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "prediction_scatter.png"), dpi=300)
plt.close()
print(f"✓ 预测散点图已保存: prediction_scatter.png")

print(f"\n所有结果已保存到: {out_dir}")
print("\n=== 完成 ===")

