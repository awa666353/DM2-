"""
临床基准模型训练与ROC/PRC双面板图绘制
适用于已有其他模型预测概率的情况
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import warnings
warnings.filterwarnings('ignore')

# ==================== 中文字体设置 ====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置参数 ====================
# 临床基准模型使用的协变量
CLINICAL_BASELINE_COVARIATES = ["age", "sex", "BMI", "hipc", "smoke", "alc", "DM_father", "DM_mother"]

# ==================== 函数定义 ====================

def train_clinical_baseline_with_imputation(X_train, y_train, X_test, y_test, feature_names=None):
    """
    训练临床基准模型，使用训练集统计填补缺失值
    
    参数:
        X_train: 训练集特征 (DataFrame或numpy array)
        y_train: 训练集标签
        X_test: 测试集特征 (DataFrame或numpy array)
        y_test: 测试集标签
        feature_names: 特征名称列表（可选）
    
    返回:
        dict: 包含模型、预测概率、性能指标等
    """
    print("\n" + "=" * 60)
    print("训练临床基准模型（训练集统计填补）")
    print("=" * 60)
    
    # 转换为DataFrame以便处理
    if isinstance(X_train, pd.DataFrame):
        X_train_df = X_train.copy()
        X_test_df = X_test.copy()
        feature_names = X_train_df.columns.tolist()
    else:
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]
        X_train_df = pd.DataFrame(X_train, columns=feature_names)
        X_test_df = pd.DataFrame(X_test, columns=feature_names)
    
    # 使用训练集统计填补缺失值
    print("\n使用训练集统计填补缺失值...")
    imputation_stats = {}
    
    for col in X_train_df.columns:
        train_missing = X_train_df[col].isna().sum()
        test_missing = X_test_df[col].isna().sum()
        
        if train_missing > 0 or test_missing > 0:
            # 计算训练集的统计量
            if X_train_df[col].dtype in [np.int64, np.float64, 'int64', 'float64']:
                # 数值型：用中位数填补
                fill_value = X_train_df[col].median()
                if pd.isna(fill_value):
                    fill_value = 0
                stat_type = "median"
            else:
                # 分类型：用众数填补
                mode_values = X_train_df[col].mode()
                fill_value = mode_values[0] if len(mode_values) > 0 else 0
                stat_type = "mode"
            
            # 填补训练集和测试集
            X_train_df[col].fillna(fill_value, inplace=True)
            X_test_df[col].fillna(fill_value, inplace=True)
            
            imputation_stats[col] = {
                'train_missing': train_missing,
                'test_missing': test_missing,
                'fill_value': fill_value,
                'stat_type': stat_type
            }
            
            print(f"  {col}: 训练集缺失={train_missing}, 测试集缺失={test_missing}, "
                  f"填补值={fill_value:.4f} ({stat_type})")
    
    if not imputation_stats:
        print("  无缺失值需要填补")
    
    # 转换为numpy数组
    X_train_clean = X_train_df.values
    X_test_clean = X_test_df.values
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test_clean)
    
    # 训练模型（L2正则化）
    model = LogisticRegression(
        penalty='l2', 
        C=1.0, 
        max_iter=1000, 
        random_state=42, 
        solver='lbfgs'
    )
    model.fit(X_train_scaled, y_train)
    
    # 预测
    y_pred_proba_train = model.predict_proba(X_train_scaled)[:, 1]
    y_pred_proba_test = model.predict_proba(X_test_scaled)[:, 1]
    
    # 计算指标
    train_auc = auc(*roc_curve(y_train, y_pred_proba_train)[:2])
    test_auc = auc(*roc_curve(y_test, y_pred_proba_test)[:2])
    train_auprc = average_precision_score(y_train, y_pred_proba_train)
    test_auprc = average_precision_score(y_test, y_pred_proba_test)
    
    print(f"\n训练集性能: AUC = {train_auc:.4f}, AUPRC = {train_auprc:.4f}")
    print(f"测试集性能: AUC = {test_auc:.4f}, AUPRC = {test_auprc:.4f}")
    
    # 特征重要性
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
        'feature_importance': feature_importance,
        'imputation_stats': imputation_stats
    }


def plot_roc_prc_combined(all_predictions, y_test, model_names, save_path, 
                          colors=None, figsize=(16, 7)):
    """
    绘制双面板图：左图ROC，右图PRC（论文级质量）
    
    参数:
        all_predictions: dict，键为模型名，值为预测概率数组
        y_test: 真实标签
        model_names: 模型名称列表（显示用）
        save_path: 保存路径
        colors: 颜色列表（可选）
        figsize: 图形大小
    """
    if colors is None:
        # 论文级配色
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # 创建双面板图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # ========== 左图：ROC曲线 ==========
    for i, (model_key, y_pred) in enumerate(all_predictions.items()):
        if y_pred is not None and len(y_pred) == len(y_test):
            fpr, tpr, _ = roc_curve(y_test, y_pred)
            auc_score = auc(fpr, tpr)
            ax1.plot(fpr, tpr, color=colors[i % len(colors)], 
                    lw=2.5 if i < len(all_predictions) - 1 else 3.0,  # 最后一个模型稍粗
                    label=f'{model_names[i]} (AUC = {auc_score:.3f})')
    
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
    
    for i, (model_key, y_pred) in enumerate(all_predictions.items()):
        if y_pred is not None and len(y_pred) == len(y_test):
            precision, recall, _ = precision_recall_curve(y_test, y_pred)
            auprc_score = average_precision_score(y_test, y_pred)
            ax2.plot(recall, precision, color=colors[i % len(colors)],
                    lw=2.5 if i < len(all_predictions) - 1 else 3.0,
                    label=f'{model_names[i]} (AUPRC = {auprc_score:.3f})')
    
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


def generate_performance_table(all_predictions, y_test, model_names, save_path=None):
    """
    生成性能对比表
    
    参数:
        all_predictions: dict，键为模型名，值为预测概率数组
        y_test: 真实标签
        model_names: 模型名称列表
        save_path: 保存路径（可选）
    
    返回:
        DataFrame: 性能对比表
    """
    results = []
    
    for i, (model_key, y_pred) in enumerate(all_predictions.items()):
        if y_pred is not None and len(y_pred) == len(y_test):
            fpr, tpr, _ = roc_curve(y_test, y_pred)
            auc_score = auc(fpr, tpr)
            auprc_score = average_precision_score(y_test, y_pred)
            
            results.append({
                'Model': model_names[i],
                'AUC': round(auc_score, 3),
                'AUPRC': round(auprc_score, 3)
            })
    
    performance_df = pd.DataFrame(results)
    
    if save_path:
        performance_df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"性能对比表已保存至: {save_path}")
    
    return performance_df


# ==================== 主函数示例 ====================
if __name__ == "__main__":
    """
    使用示例：
    
    假设你已经有了：
    - train_df, test_df: 训练集和测试集DataFrame
    - y_train, y_test: 训练集和测试集标签
    - pred_protein_test: 蛋白质组模型预测概率
    - pred_metab_test: 代谢组模型预测概率
    - pred_microbe_test: 微生物组模型预测概率
    - pred_stack_test: Stacking模型预测概率
    """
    
    print("=" * 60)
    print("临床基准模型训练与ROC/PRC绘图")
    print("=" * 60)
    
    # ========== 步骤1: 准备数据 ==========
    # 注意：这里需要根据你的实际数据调整
    # 假设 train_df, test_df, y_train, y_test 已经存在
    
    # 示例：从现有脚本中获取数据
    # train_df = ... (你的训练集DataFrame)
    # test_df = ... (你的测试集DataFrame)
    # y_train = ... (你的训练集标签)
    # y_test = ... (你的测试集标签)
    
    # ========== 步骤2: 训练临床基准模型 ==========
    # 提取临床协变量
    # clinical_features = [col for col in CLINICAL_BASELINE_COVARIATES 
    #                     if col in train_df.columns]
    # X_clinical_train = train_df[clinical_features]
    # X_clinical_test = test_df[clinical_features]
    # 
    # clinical_result = train_clinical_baseline_with_imputation(
    #     X_clinical_train, y_train, X_clinical_test, y_test
    # )
    # pred_clinical_test = clinical_result['y_pred_proba_test']
    
    # ========== 步骤3: 收集所有模型的预测概率 ==========
    # all_predictions = {
    #     'clinical': pred_clinical_test,
    #     'protein': pred_protein_test,
    #     'metabolomics': pred_metab_test,
    #     'microbiome': pred_microbe_test,
    #     'stacking': pred_stack_test
    # }
    # 
    # model_names = ['Clinical Baseline', 'Proteomics', 'Metabolomics', 
    #                'Microbiome', 'Stacking']
    
    # ========== 步骤4: 绘制双面板图 ==========
    # plot_roc_prc_combined(
    #     all_predictions, y_test, model_names,
    #     save_path="ROC_PRC_combined.png"
    # )
    
    # ========== 步骤5: 生成性能对比表 ==========
    # performance_table = generate_performance_table(
    #     all_predictions, y_test, model_names,
    #     save_path="performance_summary.csv"
    # )
    # print("\n性能对比表:")
    # print(performance_table.to_string(index=False))
    
    print("\n代码已准备就绪！请根据你的实际数据调整变量名。")

