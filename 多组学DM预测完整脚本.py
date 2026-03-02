"""
多组学疾病预测分析完整脚本
包括：临床基准模型、蛋白质组模型、代谢组模型、微生物组模型、多组学Stacking模型
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression, ElasticNetCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import lightgbm as lgb
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置参数 ====================
# 临床基准模型使用的协变量（用户指定）
CLINICAL_BASELINE_COVARIATES = ["age", "sex", "BMI", "hipc", "smoke", "alc", "DM_father", "DM_mother"]

# 其他模型使用的临床协变量
CLINICAL_COVARIATES = ["age", "sex", "BMI", "DM_father", "DM_mother"]

# 选定的蛋白质特征
SELECTED_PROTEINS = [
    "p01024", "a0a0b4j1v6", "p04003", "p05546", "p35251", "a6nfn9",
    "p02760", "p08603", "q14587", "q4vnc0", "a0a0b4j1x5", "q13129",
    "p04004", "p05166", "p10643", "a6ngw2", "q15848", "q76n89",
    "q6zrv2", "p05452"
]

# 选定的代谢物特征（注意：用户提供的列表看起来是微生物名称，这里按用户要求使用）
SELECTED_METABOLITES = [
    "s__Alistipes_putredinis", "s__Bacteroides_vulgatus", "s__Clostridium_clostridioforme",
    "s__Coprococcus_comes", "s__Flavonifractor_plautii", "s__Gemmiger_formicilis",
    "s__Megasphaera_elsdenii", "s__Ruminococcus_torques", "s__Akkermansia_muciniphila",
    "s__Alistipes_indistinctus", "s__Alistipes_shahii", "s__Anaerostipes_hadrus",
    "s__Anaerotruncus_colihominis", "s__Bacteroides_cellulosilyticus", "s__Bacteroides_finegoldii"
]

# 选定的微生物特征
SELECTED_MICROBES = [
    "s__Alistipes_putredinis", "s__Bacteroides_vulgatus", "s__Clostridium_clostridioforme",
    "s__Coprococcus_comes", "s__Flavonifractor_plautii", "s__Gemmiger_formicilis",
    "s__Megasphaera_elsdenii", "s__Ruminococcus_torques", "s__Akkermansia_muciniphila",
    "s__Alistipes_indistinctus", "s__Alistipes_shahii", "s__Anaerostipes_hadrus",
    "s__Anaerotruncus_colihominis", "s__Bacteroides_cellulosilyticus", "s__Bacteroides_finegoldii"
]

OUTPUT_DIR = "Multiomics_DM_Prediction_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 数据读取与合并函数 ====================
def load_and_merge_data():
    """读取三个组学数据并基于sampleid+visit合并"""
    print("=" * 60)
    print("步骤1: 读取数据文件")
    print("=" * 60)
    
    # 读取蛋白质组数据（基准数据）
    protein_path = "date/蛋白质组数据v1v2v3.csv"
    print(f"读取蛋白质组数据: {protein_path}")
    protein_df = pd.read_csv(protein_path)
    print(f"蛋白质组数据形状: {protein_df.shape}")
    print(f"蛋白质组列: sampleid, visit, DM, 临床协变量 + 蛋白质特征")
    
    # 读取代谢组学数据
    metabo_path = "date/代谢组学数据v1v2v3v4.csv"
    print(f"\n读取代谢组学数据: {metabo_path}")
    metabo_df = pd.read_csv(metabo_path)
    print(f"代谢组学数据形状: {metabo_df.shape}")
    
    # 读取微生物组学数据
    microbe_path = "date/微生物组学数据v2v3.csv"
    print(f"\n读取微生物组学数据: {microbe_path}")
    microbe_df = pd.read_csv(microbe_path)
    print(f"微生物组学数据形状: {microbe_df.shape}")
    
    # 确保关键列存在
    assert 'sampleid' in protein_df.columns, "蛋白质组数据缺少sampleid列"
    assert 'visit' in protein_df.columns, "蛋白质组数据缺少visit列"
    assert 'DM' in protein_df.columns, "蛋白质组数据缺少DM列"
    
    # 以蛋白质组为基准，合并其他组学
    print("\n" + "=" * 60)
    print("步骤2: 合并数据（基于sampleid + visit）")
    print("=" * 60)
    
    # 选择蛋白质组的关键列
    protein_key_cols = ['sampleid', 'visit', 'DM'] + CLINICAL_COVARIATES
    protein_key_cols = [col for col in protein_key_cols if col in protein_df.columns]
    merged_df = protein_df[protein_key_cols].copy()
    
    # 合并代谢组学数据
    if 'sampleid' in metabo_df.columns and 'visit' in metabo_df.columns:
        print(f"\n合并代谢组学数据...")
        print(f"合并前样本数: {len(merged_df)}")
        merged_df = merged_df.merge(
            metabo_df[['sampleid', 'visit'] + [col for col in SELECTED_METABOLITES if col in metabo_df.columns]],
            on=['sampleid', 'visit'],
            how='left'
        )
        print(f"合并后样本数: {len(merged_df)}")
    else:
        print("警告: 代谢组学数据缺少sampleid或visit列")
    
    # 合并微生物组学数据
    if 'sampleid' in microbe_df.columns and 'visit' in microbe_df.columns:
        print(f"\n合并微生物组学数据...")
        print(f"合并前样本数: {len(merged_df)}")
        merged_df = merged_df.merge(
            microbe_df[['sampleid', 'visit'] + [col for col in SELECTED_MICROBES if col in microbe_df.columns]],
            on=['sampleid', 'visit'],
            how='left'
        )
        print(f"合并后样本数: {len(merged_df)}")
    else:
        print("警告: 微生物组学数据缺少sampleid或visit列")
    
    # 添加蛋白质特征（基于sampleid+visit匹配）
    protein_features = [col for col in SELECTED_PROTEINS if col in protein_df.columns]
    if protein_features:
        print(f"\n添加蛋白质特征...")
        # 创建临时合并键用于匹配
        protein_temp = protein_df[['sampleid', 'visit'] + protein_features].copy()
        merged_df = merged_df.merge(
            protein_temp,
            on=['sampleid', 'visit'],
            how='left'
        )
        print(f"添加了 {len(protein_features)} 个蛋白质特征")
    
    print(f"\n最终合并数据形状: {merged_df.shape}")
    print(f"DM分布:\n{merged_df['DM'].value_counts()}")
    print(f"DM阳性率: {merged_df['DM'].mean():.4f}")
    
    return merged_df

# ==================== 数据清洗与填补函数 ====================
def clean_and_impute_data(df):
    """清洗数据并用中位数填补缺失值"""
    print("\n" + "=" * 60)
    print("步骤3: 数据清洗与缺失值填补")
    print("=" * 60)
    
    df_clean = df.copy()
    
    # 移除DM缺失的样本
    initial_count = len(df_clean)
    df_clean = df_clean.dropna(subset=['DM'])
    print(f"移除DM缺失样本: {initial_count} -> {len(df_clean)}")
    
    # 对数值型特征用中位数填补
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ['sampleid', 'DM']]
    
    print(f"\n填补缺失值（中位数）...")
    for col in numeric_cols:
        if df_clean[col].isna().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"  {col}: 填补了 {df_clean[col].isna().sum()} 个缺失值 -> 中位数={median_val:.4f}")
    
    # 检查是否还有缺失值
    missing_cols = df_clean.columns[df_clean.isna().any()].tolist()
    if missing_cols:
        print(f"\n警告: 以下列仍有缺失值: {missing_cols}")
        # 用0填补剩余的缺失值
        df_clean[missing_cols] = df_clean[missing_cols].fillna(0)
    
    # 重置索引，确保索引是从0开始的连续整数（用于GroupShuffleSplit）
    df_clean = df_clean.reset_index(drop=True)
    
    print(f"\n清洗后数据形状: {df_clean.shape}")
    print(f"DM分布:\n{df_clean['DM'].value_counts()}")
    
    return df_clean

# ==================== 数据分割函数 ====================
def split_data_by_group(X, y, groups, test_size=0.2, random_state=42):
    """使用GroupShuffleSplit确保同一个sampleid在同一集合"""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups))
    return train_idx, test_idx

# ==================== 单模型训练函数 ====================
def train_clinical_baseline(X_train, y_train, X_test, y_test):
    """训练临床基准模型（Logistic Regression L2）
    使用训练集统计填补缺失值
    """
    print("\n" + "=" * 60)
    print("训练临床基准模型")
    print("=" * 60)
    
    # 复制数据框以避免修改原始数据
    X_train_df = X_train.copy() if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(X_train.shape[1])])
    X_test_df = X_test.copy() if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=X_train_df.columns)
    
    # 使用训练集统计填补缺失值
    print("使用训练集统计填补缺失值...")
    for col in X_train_df.columns:
        if X_train_df[col].isna().sum() > 0 or X_test_df[col].isna().sum() > 0:
            # 计算训练集的统计量
            if X_train_df[col].dtype in [np.int64, np.float64]:
                # 数值型：用中位数填补
                fill_value = X_train_df[col].median()
                if pd.isna(fill_value):
                    fill_value = 0
            else:
                # 分类型：用众数填补
                fill_value = X_train_df[col].mode()[0] if len(X_train_df[col].mode()) > 0 else 0
            
            # 填补训练集和测试集
            X_train_df[col].fillna(fill_value, inplace=True)
            X_test_df[col].fillna(fill_value, inplace=True)
            print(f"  {col}: 训练集缺失 {X_train_df[col].isna().sum()}, 测试集缺失 {X_test_df[col].isna().sum()}, 填补值={fill_value}")
    
    # 转换为numpy数组
    X_train_clean = X_train_df.values
    X_test_clean = X_test_df.values
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test_clean)
    
    # 训练模型（L2正则化）
    model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, random_state=42, solver='lbfgs')
    model.fit(X_train_scaled, y_train)
    
    # 预测
    y_pred_proba_train = model.predict_proba(X_train_scaled)[:, 1]
    y_pred_proba_test = model.predict_proba(X_test_scaled)[:, 1]
    
    # 计算指标
    train_auc = auc(*roc_curve(y_train, y_pred_proba_train)[:2])
    test_auc = auc(*roc_curve(y_test, y_pred_proba_test)[:2])
    train_auprc = average_precision_score(y_train, y_pred_proba_train)
    test_auprc = average_precision_score(y_test, y_pred_proba_test)
    
    print(f"训练集 AUC: {train_auc:.4f}, AUPRC: {train_auprc:.4f}")
    print(f"测试集 AUC: {test_auc:.4f}, AUPRC: {test_auprc:.4f}")
    
    # 特征重要性（系数绝对值）
    feature_names = X_train_df.columns.tolist() if isinstance(X_train, pd.DataFrame) else [f'feature_{i}' for i in range(X_train.shape[1])]
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'coefficient': model.coef_[0],
        'abs_coefficient': np.abs(model.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)
    
    return {
        'model': model,
        'scaler': scaler,
        'train_auc': train_auc,
        'test_auc': test_auc,
        'train_auprc': train_auprc,
        'test_auprc': test_auprc,
        'y_pred_proba_test': y_pred_proba_test,
        'feature_importance': feature_importance
    }

def train_protein_model(X_train, y_train, X_test, y_test):
    """训练蛋白质组模型（Logistic Regression with ElasticNet）"""
    print("\n" + "=" * 60)
    print("训练蛋白质组模型")
    print("=" * 60)
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 使用LogisticRegression with ElasticNet penalty
    # 使用saga solver支持elasticnet
    model = LogisticRegression(
        penalty='elasticnet',
        l1_ratio=0.5,  # L1和L2的混合比例
        C=1.0,
        max_iter=2000,
        random_state=42,
        solver='saga'
    )
    model.fit(X_train_scaled, y_train)
    
    print(f"L1 ratio: {model.l1_ratio:.4f}")
    print(f"C (正则化强度): {model.C:.4f}")
    
    # 预测概率
    y_pred_proba_train = model.predict_proba(X_train_scaled)[:, 1]
    y_pred_proba_test = model.predict_proba(X_test_scaled)[:, 1]
    
    # 计算指标
    train_auc = auc(*roc_curve(y_train, y_pred_proba_train)[:2])
    test_auc = auc(*roc_curve(y_test, y_pred_proba_test)[:2])
    train_auprc = average_precision_score(y_train, y_pred_proba_train)
    test_auprc = average_precision_score(y_test, y_pred_proba_test)
    
    print(f"训练集 AUC: {train_auc:.4f}, AUPRC: {train_auprc:.4f}")
    print(f"测试集 AUC: {test_auc:.4f}, AUPRC: {test_auprc:.4f}")
    
    # 特征重要性（系数绝对值）
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'coefficient': model.coef_[0],
        'abs_coefficient': np.abs(model.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)
    
    return {
        'model': model,
        'scaler': scaler,
        'train_auc': train_auc,
        'test_auc': test_auc,
        'train_auprc': train_auprc,
        'test_auprc': test_auprc,
        'y_pred_proba_test': y_pred_proba_test,
        'feature_importance': feature_importance
    }

def train_metabolomics_model(X_train, y_train, X_test, y_test):
    """训练代谢组模型（LassoCV）"""
    print("\n" + "=" * 60)
    print("训练代谢组模型")
    print("=" * 60)
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 使用LassoCV自动选择最优参数
    model = LassoCV(cv=5, max_iter=2000, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    print(f"最优alpha: {model.alpha_:.4f}")
    
    # 预测（Lasso返回连续值，需要转换为概率）
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    # 使用sigmoid函数转换为概率
    y_pred_proba_train = 1 / (1 + np.exp(-y_pred_train))
    y_pred_proba_test = 1 / (1 + np.exp(-y_pred_test))
    
    # 确保概率在[0,1]范围内
    y_pred_proba_train = np.clip(y_pred_proba_train, 0, 1)
    y_pred_proba_test = np.clip(y_pred_proba_test, 0, 1)
    
    # 计算指标
    train_auc = auc(*roc_curve(y_train, y_pred_proba_train)[:2])
    test_auc = auc(*roc_curve(y_test, y_pred_proba_test)[:2])
    train_auprc = average_precision_score(y_train, y_pred_proba_train)
    test_auprc = average_precision_score(y_test, y_pred_proba_test)
    
    print(f"训练集 AUC: {train_auc:.4f}, AUPRC: {train_auprc:.4f}")
    print(f"测试集 AUC: {test_auc:.4f}, AUPRC: {test_auprc:.4f}")
    
    # 特征重要性（系数绝对值）
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'coefficient': model.coef_,
        'abs_coefficient': np.abs(model.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    
    return {
        'model': model,
        'scaler': scaler,
        'train_auc': train_auc,
        'test_auc': test_auc,
        'train_auprc': train_auprc,
        'test_auprc': test_auprc,
        'y_pred_proba_test': y_pred_proba_test,
        'feature_importance': feature_importance
    }

def train_microbiome_model(X_train, y_train, X_test, y_test):
    """训练微生物组模型（LightGBM）"""
    print("\n" + "=" * 60)
    print("训练微生物组模型")
    print("=" * 60)
    
    # 计算类别权重处理不平衡
    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    
    print(f"正样本数: {pos_count}, 负样本数: {neg_count}")
    print(f"scale_pos_weight: {scale_pos_weight:.4f}")
    
    # 训练LightGBM模型
    train_data = lgb.Dataset(X_train, label=y_train)
    
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[train_data],
        callbacks=[lgb.early_stopping(stopping_rounds=20), lgb.log_evaluation(0)]
    )
    
    # 预测
    y_pred_proba_train = model.predict(X_train, num_iteration=model.best_iteration)
    y_pred_proba_test = model.predict(X_test, num_iteration=model.best_iteration)
    
    # 计算指标
    train_auc = auc(*roc_curve(y_train, y_pred_proba_train)[:2])
    test_auc = auc(*roc_curve(y_test, y_pred_proba_test)[:2])
    train_auprc = average_precision_score(y_train, y_pred_proba_train)
    test_auprc = average_precision_score(y_test, y_pred_proba_test)
    
    print(f"训练集 AUC: {train_auc:.4f}, AUPRC: {train_auprc:.4f}")
    print(f"测试集 AUC: {test_auc:.4f}, AUPRC: {test_auprc:.4f}")
    
    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    
    return {
        'model': model,
        'train_auc': train_auc,
        'test_auc': test_auc,
        'train_auprc': train_auprc,
        'test_auprc': test_auprc,
        'y_pred_proba_test': y_pred_proba_test,
        'feature_importance': feature_importance
    }

# ==================== Stacking训练函数 ====================
def train_stacking_model(base_models_results, y_test):
    """训练Stacking元模型"""
    print("\n" + "=" * 60)
    print("训练多组学Stacking模型")
    print("=" * 60)
    
    # 收集所有base model的预测概率作为特征
    stacking_features = np.column_stack([
        base_models_results['clinical']['y_pred_proba_test'],
        base_models_results['protein']['y_pred_proba_test'],
        base_models_results['metabolomics']['y_pred_proba_test'],
        base_models_results['microbiome']['y_pred_proba_test']
    ])
    
    feature_names = ['Clinical', 'Protein', 'Metabolomics', 'Microbiome']
    
    # 训练元模型（Logistic Regression）
    meta_model = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')
    meta_model.fit(stacking_features, y_test)
    
    # 预测
    y_pred_proba_test = meta_model.predict_proba(stacking_features)[:, 1]
    
    # 计算指标
    test_auc = auc(*roc_curve(y_test, y_pred_proba_test)[:2])
    test_auprc = average_precision_score(y_test, y_pred_proba_test)
    
    print(f"测试集 AUC: {test_auc:.4f}, AUPRC: {test_auprc:.4f}")
    print(f"\n元模型权重:")
    for name, weight in zip(feature_names, meta_model.coef_[0]):
        print(f"  {name}: {weight:.4f}")
    
    # 元模型权重
    meta_weights = pd.DataFrame({
        'base_model': feature_names,
        'weight': meta_model.coef_[0],
        'intercept': meta_model.intercept_[0]
    })
    
    return {
        'model': meta_model,
        'test_auc': test_auc,
        'test_auprc': test_auprc,
        'y_pred_proba_test': y_pred_proba_test,
        'meta_weights': meta_weights
    }

# ==================== 绘图函数 ====================
def plot_roc_prc_combined(all_results, y_test, save_path):
    """绘制双面板图：左图ROC，右图PRC（适合论文发表）"""
    # 设置图形大小和样式
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 定义模型顺序和颜色（论文级配色）
    model_order = ['clinical', 'protein', 'metabolomics', 'microbiome', 'stacking']
    model_names = ['Clinical Baseline', 'Proteomics', 'Metabolomics', 'Microbiome', 'Stacking']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']  # 论文级配色
    linestyles = ['-', '-', '-', '-', '-']
    linewidths = [2.5, 2.5, 2.5, 2.5, 3.0]  # Stacking稍粗
    
    # ========== 左图：ROC曲线 ==========
    for i, key in enumerate(model_order):
        if key in all_results and 'y_pred_proba_test' in all_results[key]:
            result = all_results[key]
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba_test'])
            auc_score = result.get('test_auc', auc(fpr, tpr))
            ax1.plot(fpr, tpr, color=colors[i], linestyle=linestyles[i], 
                    lw=linewidths[i], label=f'{model_names[i]} (AUC = {auc_score:.3f})')
    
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
    baseline_prevalence = y_test.mean()
    
    for i, key in enumerate(model_order):
        if key in all_results and 'y_pred_proba_test' in all_results[key]:
            result = all_results[key]
            precision, recall, _ = precision_recall_curve(y_test, result['y_pred_proba_test'])
            auprc_score = result.get('test_auprc', average_precision_score(y_test, result['y_pred_proba_test']))
            ax2.plot(recall, precision, color=colors[i], linestyle=linestyles[i],
                    lw=linewidths[i], label=f'{model_names[i]} (AUPRC = {auprc_score:.3f})')
    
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
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n双面板ROC/PRC曲线已保存至: {save_path}")
    plt.close()

def plot_roc_curves(all_results, y_test, save_path):
    """绘制所有模型的ROC曲线对比图（保留用于兼容性）"""
    plot_roc_prc_combined(all_results, y_test, save_path.replace('.png', '_combined.png'))

def plot_prc_curves(all_results, y_test, save_path):
    """绘制所有模型的PRC曲线对比图（保留用于兼容性）"""
    # 已合并到双面板图中，此函数保留用于兼容性
    pass

# ==================== 主函数 ====================
def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("多组学疾病预测分析 - 完整流程")
    print("=" * 60)
    
    # 1. 读取和合并数据
    merged_df = load_and_merge_data()
    
    # 2. 清洗和填补数据
    df_clean = clean_and_impute_data(merged_df)
    
    # 3. 准备特征和标签
    print("\n" + "=" * 60)
    print("步骤4: 准备特征和标签")
    print("=" * 60)
    
    # 提取临床协变量
    clinical_features = [col for col in CLINICAL_COVARIATES if col in df_clean.columns]
    print(f"临床协变量: {clinical_features}")
    
    # 提取蛋白质特征
    protein_features = [col for col in SELECTED_PROTEINS if col in df_clean.columns]
    print(f"蛋白质特征数量: {len(protein_features)}")
    
    # 提取代谢物特征
    metabolomics_features = [col for col in SELECTED_METABOLITES if col in df_clean.columns]
    print(f"代谢物特征数量: {len(metabolomics_features)}")
    
    # 提取微生物特征
    microbiome_features = [col for col in SELECTED_MICROBES if col in df_clean.columns]
    print(f"微生物特征数量: {len(microbiome_features)}")
    
    # 准备标签
    y = df_clean['DM'].values
    groups = df_clean['sampleid'].values
    
    # 4. 数据分割（使用GroupShuffleSplit）
    print("\n" + "=" * 60)
    print("步骤5: 数据分割（GroupShuffleSplit）")
    print("=" * 60)
    
    # 创建特征矩阵用于分割
    X_dummy = df_clean[clinical_features].values
    train_idx, test_idx = split_data_by_group(X_dummy, y, groups, test_size=0.2, random_state=42)
    
    print(f"训练集样本数: {len(train_idx)}")
    print(f"测试集样本数: {len(test_idx)}")
    print(f"训练集DM分布:\n{pd.Series(y[train_idx]).value_counts()}")
    print(f"测试集DM分布:\n{pd.Series(y[test_idx]).value_counts()}")
    
    y_train, y_test = y[train_idx], y[test_idx]
    
    # 5. 训练各个模型
    print("\n" + "=" * 60)
    print("步骤6: 训练各个模型")
    print("=" * 60)
    
    all_results = {}
    
    # 5.1 临床基准模型（使用用户指定的协变量）
    clinical_baseline_features = [col for col in CLINICAL_BASELINE_COVARIATES if col in df_clean.columns]
    print(f"\n临床基准模型使用的协变量: {clinical_baseline_features}")
    if not clinical_baseline_features:
        print("警告: 未找到任何临床基准协变量，使用默认临床协变量")
        clinical_baseline_features = clinical_features
    
    clinical_baseline_col_idx = [df_clean.columns.get_loc(col) for col in clinical_baseline_features]
    X_clinical_baseline_train = df_clean.iloc[train_idx, clinical_baseline_col_idx]
    X_clinical_baseline_test = df_clean.iloc[test_idx, clinical_baseline_col_idx]
    all_results['clinical'] = train_clinical_baseline(X_clinical_baseline_train, y_train, X_clinical_baseline_test, y_test)
    
    # 5.2 蛋白质组模型
    protein_col_idx = [df_clean.columns.get_loc(col) for col in clinical_features + protein_features]
    X_protein_train = df_clean.iloc[train_idx, protein_col_idx]
    X_protein_test = df_clean.iloc[test_idx, protein_col_idx]
    all_results['protein'] = train_protein_model(X_protein_train, y_train, X_protein_test, y_test)
    
    # 5.3 代谢组模型
    if metabolomics_features:
        metabo_col_idx = [df_clean.columns.get_loc(col) for col in clinical_features + metabolomics_features]
        X_metabo_train = df_clean.iloc[train_idx, metabo_col_idx]
        X_metabo_test = df_clean.iloc[test_idx, metabo_col_idx]
        all_results['metabolomics'] = train_metabolomics_model(X_metabo_train, y_train, X_metabo_test, y_test)
    else:
        print("\n警告: 未找到代谢物特征，跳过代谢组模型")
        # 创建一个虚拟结果
        all_results['metabolomics'] = {
            'y_pred_proba_test': np.random.random(len(y_test)) * 0.1,
            'test_auc': 0.5,
            'test_auprc': y_test.mean()
        }
    
    # 5.4 微生物组模型
    if microbiome_features:
        microbe_col_idx = [df_clean.columns.get_loc(col) for col in clinical_features + microbiome_features]
        X_microbe_train = df_clean.iloc[train_idx, microbe_col_idx]
        X_microbe_test = df_clean.iloc[test_idx, microbe_col_idx]
        all_results['microbiome'] = train_microbiome_model(X_microbe_train, y_train, X_microbe_test, y_test)
    else:
        print("\n警告: 未找到微生物特征，跳过微生物组模型")
        # 创建一个虚拟结果
        all_results['microbiome'] = {
            'y_pred_proba_test': np.random.random(len(y_test)) * 0.1,
            'test_auc': 0.5,
            'test_auprc': y_test.mean()
        }
    
    # 5.5 Stacking模型
    all_results['stacking'] = train_stacking_model(all_results, y_test)
    
    # 6. 保存结果
    print("\n" + "=" * 60)
    print("步骤7: 保存结果")
    print("=" * 60)
    
    # 6.1 保存模型性能汇总（格式化输出）
    performance_summary = pd.DataFrame({
        'Model': ['Clinical Baseline', 'Proteomics', 'Metabolomics', 'Microbiome', 'Stacking'],
        'AUC': [
            all_results['clinical']['test_auc'],
            all_results['protein']['test_auc'],
            all_results['metabolomics']['test_auc'],
            all_results['microbiome']['test_auc'],
            all_results['stacking']['test_auc']
        ],
        'AUPRC': [
            all_results['clinical']['test_auprc'],
            all_results['protein']['test_auprc'],
            all_results['metabolomics']['test_auprc'],
            all_results['microbiome']['test_auprc'],
            all_results['stacking']['test_auprc']
        ]
    })
    
    # 格式化数值（保留3位小数）
    performance_summary['AUC'] = performance_summary['AUC'].round(3)
    performance_summary['AUPRC'] = performance_summary['AUPRC'].round(3)
    
    performance_summary.to_csv(f"{OUTPUT_DIR}/model_performance_summary.csv", index=False, encoding='utf-8-sig')
    print(f"模型性能汇总已保存至: {OUTPUT_DIR}/model_performance_summary.csv")
    
    # 6.2 保存预测概率
    sampleid_col_idx = df_clean.columns.get_loc('sampleid')
    visit_col_idx = df_clean.columns.get_loc('visit')
    predictions_df = pd.DataFrame({
        'sampleid': df_clean.iloc[test_idx, sampleid_col_idx].values,
        'visit': df_clean.iloc[test_idx, visit_col_idx].values,
        'y_true': y_test,
        'prob_clinical': all_results['clinical']['y_pred_proba_test'],
        'prob_protein': all_results['protein']['y_pred_proba_test'],
        'prob_metabolomics': all_results['metabolomics']['y_pred_proba_test'],
        'prob_microbiome': all_results['microbiome']['y_pred_proba_test'],
        'prob_stacking': all_results['stacking']['y_pred_proba_test']
    })
    predictions_df.to_csv(f"{OUTPUT_DIR}/predictions.csv", index=False, encoding='utf-8-sig')
    print(f"预测概率表已保存至: {OUTPUT_DIR}/predictions.csv")
    
    # 6.3 保存特征重要性
    all_results['clinical']['feature_importance'].to_csv(
        f"{OUTPUT_DIR}/clinical_feature_importance.csv", index=False, encoding='utf-8-sig')
    all_results['protein']['feature_importance'].to_csv(
        f"{OUTPUT_DIR}/protein_feature_importance.csv", index=False, encoding='utf-8-sig')
    all_results['metabolomics']['feature_importance'].to_csv(
        f"{OUTPUT_DIR}/metabolomics_feature_importance.csv", index=False, encoding='utf-8-sig')
    all_results['microbiome']['feature_importance'].to_csv(
        f"{OUTPUT_DIR}/microbiome_feature_importance.csv", index=False, encoding='utf-8-sig')
    all_results['stacking']['meta_weights'].to_csv(
        f"{OUTPUT_DIR}/stacking_meta_weights.csv", index=False, encoding='utf-8-sig')
    print(f"特征重要性已保存至: {OUTPUT_DIR}/")
    
    # 6.4 绘制双面板ROC和PRC曲线（论文级）
    plot_roc_prc_combined(all_results, y_test, f"{OUTPUT_DIR}/ROC_PRC_combined.png")
    
    # 同时保存单独的ROC和PRC图（用于兼容性）
    plot_roc_curves(all_results, y_test, f"{OUTPUT_DIR}/ROC_curves.png")
    
    # 7. 打印最终汇总（美化输出）
    print("\n" + "=" * 60)
    print("最终结果汇总 - 模型性能对比")
    print("=" * 60)
    print("\n" + performance_summary.to_string(index=False))
    print(f"\n基线患病率 (Baseline Prevalence): {y_test.mean():.4f}")
    print(f"测试集样本数: {len(y_test)} (阳性: {y_test.sum()}, 阴性: {len(y_test) - y_test.sum()})")
    
    print("\n" + "=" * 60)
    print("分析完成！所有结果已保存至:", OUTPUT_DIR)
    print("=" * 60)

if __name__ == "__main__":
    main()

