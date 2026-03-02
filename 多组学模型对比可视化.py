"""
多组学预测模型对比可视化脚本
包含：ROC曲线、PRC曲线、柱状图、性能表格
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_curve, auc, roc_auc_score,
    precision_recall_curve, average_precision_score,
    mean_squared_error, r2_score
)
import warnings
warnings.filterwarnings('ignore')

# ==================== 中文字体设置 ====================
# 尝试多种中文字体，确保至少有一个可用
import matplotlib.font_manager as fm

# 获取系统中文字体
chinese_fonts = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'STSong', 'Arial Unicode MS', 'WenQuanYi Micro Hei']
available_fonts = [f.name for f in fm.fontManager.ttflist]

# 选择可用的中文字体
selected_font = None
for font in chinese_fonts:
    if font in available_fonts:
        selected_font = font
        break

# 设置字体
if selected_font:
    matplotlib.rcParams['font.sans-serif'] = [selected_font] + matplotlib.rcParams['font.sans-serif']
    plt.rcParams['font.sans-serif'] = [selected_font] + plt.rcParams['font.sans-serif']
    print(f"✓ 使用中文字体: {selected_font}")
else:
    # 如果没有找到中文字体，尝试设置默认字体
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    print("⚠️  警告: 未找到中文字体，可能无法正确显示中文")
    print("   建议: 安装 SimHei 或 Microsoft YaHei 字体")

matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号
plt.rcParams['axes.unicode_minus'] = False

# 设置seaborn样式
sns.set_style("whitegrid")
sns.set_palette("Set2")

# ==================== 配置参数 ====================
# 临床基准模型使用的协变量
CLINICAL_COVARIATES = ['age', 'sex', 'BMI', 'DM_father', 'DM_mother', 'DM_med']

# 输出目录
OUTPUT_DIR = "Model_Comparison_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 函数定义 ====================

def detect_task_type(y_true, y_pred_sample):
    """
    自动检测任务是分类还是回归
    通过检查y_true和y_pred的值域判断
    """
    # 移除NaN值
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred_sample))
    y_true_clean = y_true[valid_mask]
    y_pred_clean = y_pred_sample[valid_mask]
    
    if len(y_true_clean) == 0:
        return "classification"  # 默认返回分类
    
    y_true_unique = np.unique(y_true_clean)
    
    # 如果y_true只有0和1，且y_pred在[0,1]范围内，很可能是分类
    if len(y_true_unique) == 2 and set(y_true_unique).issubset({0, 1}):
        if np.all((y_pred_clean >= 0) & (y_pred_clean <= 1)):
            return "classification"
    
    # 否则认为是回归
    return "regression"


def train_clinical_baseline(X_train, y_train, X_test, y_test, task_type="classification"):
    """
    训练临床基准模型
    
    参数:
        X_train: 训练集特征（DataFrame）
        y_train: 训练集标签
        X_test: 测试集特征（DataFrame）
        y_test: 测试集标签
        task_type: "classification" 或 "regression"
    
    返回:
        预测结果（概率或连续值）
    """
    print("\n" + "=" * 60)
    print("训练临床基准模型")
    print("=" * 60)
    
    # 复制数据框
    X_train_clean = X_train.copy()
    X_test_clean = X_test.copy()
    
    # 使用训练集统计填补缺失值
    print("使用训练集统计填补缺失值...")
    for col in X_train_clean.columns:
        train_missing = X_train_clean[col].isna().sum()
        test_missing = X_test_clean[col].isna().sum()
        
        if train_missing > 0 or test_missing > 0:
            if pd.api.types.is_numeric_dtype(X_train_clean[col]):
                # 数值型：用训练集中位数填补
                fill_value = X_train_clean[col].median()
                if pd.isna(fill_value):
                    fill_value = 0.0
                stat_type = "median"
            else:
                # 分类型：用训练集众数填补
                mode_val = X_train_clean[col].mode()[0] if len(X_train_clean[col].mode()) > 0 else 0
                fill_value = mode_val
                stat_type = "mode"
            
            X_train_clean[col].fillna(fill_value, inplace=True)
            X_test_clean[col].fillna(fill_value, inplace=True)
            
            if train_missing > 0 or test_missing > 0:
                print(f"  {col}: 训练集缺失={train_missing}, 测试集缺失={test_missing}, "
                      f"填补值={fill_value:.4f} ({stat_type})")
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test_clean)
    
    # 训练模型
    if task_type == "classification":
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict_proba(X_test_scaled)[:, 1]
        print(f"模型类型: Logistic Regression (分类)")
    else:
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        print(f"模型类型: Linear Regression (回归)")
    
    print(f"训练完成！")
    return y_pred


def collect_predictions(y_test, predictions_dict):
    """
    收集所有模型的预测结果，自动检测变量名
    
    参数:
        y_test: 真实标签
        predictions_dict: 预测结果字典（可选，如果提供则直接使用）
    
    返回:
        all_predictions: 字典，包含所有模型的预测结果
        task_type: 任务类型
    """
    print("\n" + "=" * 60)
    print("收集模型预测结果")
    print("=" * 60)
    
    # 如果提供了predictions_dict，直接使用
    if predictions_dict:
        all_predictions = predictions_dict.copy()
        # 检测任务类型
        sample_pred = list(all_predictions.values())[0]
        task_type = detect_task_type(y_test, sample_pred)
        print(f"检测到任务类型: {task_type}")
        return all_predictions, task_type
    
    # 否则尝试从全局变量或文件中读取
    all_predictions = {}
    
    # 尝试检测变量名（支持多种命名方式）
    possible_names = {
        'protein': ['pred_protein', 'prob_protein', 'protein_pred', 'protein_prob'],
        'microbe': ['pred_microbe', 'prob_microbe', 'microbe_pred', 'microbe_prob', 
                    'pred_microbiome', 'prob_microbiome'],
        'metabolomics': ['pred_metab', 'prob_metab', 'metab_pred', 'metab_prob',
                        'pred_metabolomics', 'prob_metabolomics'],
        'stacking': ['pred_stack', 'prob_stack', 'stacking_pred', 'stacking_prob',
                    'pred_stacking', 'prob_stacking']
    }
    
    # 尝试从全局命名空间获取
    import __main__
    globals_dict = vars(__main__) if hasattr(__main__, '__dict__') else {}
    
    for model_name, var_names in possible_names.items():
        for var_name in var_names:
            if var_name in globals_dict:
                all_predictions[model_name] = globals_dict[var_name]
                print(f"找到 {model_name} 模型预测: {var_name}")
                break
    
    # 检测任务类型
    if all_predictions:
        sample_pred = list(all_predictions.values())[0]
        task_type = detect_task_type(y_test, sample_pred)
        print(f"检测到任务类型: {task_type}")
    else:
        print("警告: 未找到任何模型预测结果，将使用示例数据")
        task_type = "classification"
        # 创建示例数据
        n_samples = len(y_test)
        all_predictions = {
            'protein': np.random.random(n_samples) * 0.3 + 0.1,
            'microbe': np.random.random(n_samples) * 0.3 + 0.1,
            'metabolomics': np.random.random(n_samples) * 0.3 + 0.1,
            'stacking': np.random.random(n_samples) * 0.3 + 0.1
        }
    
    return all_predictions, task_type


def calculate_metrics(y_true, y_pred, task_type="classification"):
    """
    计算模型性能指标
    
    参数:
        y_true: 真实标签
        y_pred: 预测结果
        task_type: "classification" 或 "regression"
    
    返回:
        metrics: 字典，包含各种指标
    """
    # 移除NaN值
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[valid_mask]
    y_pred_clean = y_pred[valid_mask]
    
    if len(y_true_clean) == 0:
        print("警告: 所有数据都包含NaN，无法计算指标")
        if task_type == "classification":
            return {'AUC': 0.0, 'AUPRC': 0.0}
        else:
            return {'MSE': np.inf, 'R²': 0.0}
    
    if task_type == "classification":
        # 分类任务指标
        try:
            auc_score = roc_auc_score(y_true_clean, y_pred_clean)
            auprc_score = average_precision_score(y_true_clean, y_pred_clean)
            return {
                'AUC': auc_score,
                'AUPRC': auprc_score
            }
        except Exception as e:
            print(f"警告: 计算分类指标时出错: {e}")
            return {
                'AUC': 0.0,
                'AUPRC': 0.0
            }
    else:
        # 回归任务指标
        try:
            mse = mean_squared_error(y_true_clean, y_pred_clean)
            r2 = r2_score(y_true_clean, y_pred_clean)
            return {
                'MSE': mse,
                'R²': r2
            }
        except Exception as e:
            print(f"警告: 计算回归指标时出错: {e}")
            return {
                'MSE': np.inf,
                'R²': 0.0
            }


def plot_roc_curves(y_test, all_predictions, save_path):
    """
    绘制ROC曲线对比图（仅分类任务）
    """
    print("\n绘制ROC曲线...")
    
    # 确保字体设置生效
    plt.rcParams['font.sans-serif'] = matplotlib.rcParams['font.sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 模型名称和颜色
    model_names = {
        'clinical': 'Clinical Baseline',
        'clinical_lab': 'Clinical-Lab',
        'protein': 'Proteomics',
        'microbe': 'Microbiome',
        'metabolomics': 'Metabolomics',
        'stacking': 'Stacking'
    }
    
    colors = sns.color_palette("Set2", n_colors=len(all_predictions))
    
    # 绘制每条ROC曲线
    for i, (model_key, y_pred) in enumerate(all_predictions.items()):
        if y_pred is not None and len(y_pred) == len(y_test):
            # 移除NaN值
            valid_mask = ~(np.isnan(y_test) | np.isnan(y_pred))
            y_test_clean = y_test[valid_mask]
            y_pred_clean = y_pred[valid_mask]
            
            if len(y_test_clean) > 0:
                try:
                    fpr, tpr, _ = roc_curve(y_test_clean, y_pred_clean)
                    auc_score = auc(fpr, tpr)
                    
                    model_label = model_names.get(model_key, model_key)
                    ax.plot(fpr, tpr, lw=2.5, color=colors[i],
                           label=f'{model_label} (AUC = {auc_score:.3f})')
                except Exception as e:
                    print(f"警告: {model_key} 模型绘制ROC曲线时出错: {e}")
    
    # 对角线参考线
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random (AUC = 0.500)')
    
    # 美化
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('假阳性率 (False Positive Rate)', fontsize=12, fontweight='bold')
    ax.set_ylabel('真阳性率 (True Positive Rate)', fontsize=12, fontweight='bold')
    ax.set_title('ROC曲线对比', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"ROC曲线已保存: {save_path}")
    plt.close()


def plot_prc_curves(y_test, all_predictions, save_path):
    """
    绘制PRC曲线对比图（仅分类任务）
    """
    print("\n绘制PRC曲线...")
    
    # 确保字体设置生效
    plt.rcParams['font.sans-serif'] = matplotlib.rcParams['font.sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 模型名称和颜色
    model_names = {
        'clinical': 'Clinical Baseline',
        'clinical_lab': 'Clinical-Lab',
        'protein': 'Proteomics',
        'microbe': 'Microbiome',
        'metabolomics': 'Metabolomics',
        'stacking': 'Stacking'
    }
    
    colors = sns.color_palette("Set2", n_colors=len(all_predictions))
    
    # 计算baseline prevalence
    baseline_prevalence = y_test.mean()
    
    # 绘制每条PRC曲线
    for i, (model_key, y_pred) in enumerate(all_predictions.items()):
        if y_pred is not None and len(y_pred) == len(y_test):
            # 移除NaN值
            valid_mask = ~(np.isnan(y_test) | np.isnan(y_pred))
            y_test_clean = y_test[valid_mask]
            y_pred_clean = y_pred[valid_mask]
            
            if len(y_test_clean) > 0:
                try:
                    precision, recall, _ = precision_recall_curve(y_test_clean, y_pred_clean)
                    auprc_score = average_precision_score(y_test_clean, y_pred_clean)
                    
                    model_label = model_names.get(model_key, model_key)
                    ax.plot(recall, precision, lw=2.5, color=colors[i],
                           label=f'{model_label} (AUPRC = {auprc_score:.3f})')
                except Exception as e:
                    print(f"警告: {model_key} 模型绘制PRC曲线时出错: {e}")
    
    # Baseline prevalence 虚线
    ax.axhline(y=baseline_prevalence, color='gray', lw=1.5, linestyle='--',
              label=f'Baseline (AUPRC = {baseline_prevalence:.3f})', alpha=0.7)
    
    # 美化
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('召回率 (Recall)', fontsize=12, fontweight='bold')
    ax.set_ylabel('精确率 (Precision)', fontsize=12, fontweight='bold')
    ax.set_title('Precision-Recall曲线对比', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc="lower left", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"PRC曲线已保存: {save_path}")
    plt.close()


def plot_bar_charts(performance_df, task_type, save_dir):
    """
    绘制性能对比柱状图
    
    参数:
        performance_df: 性能数据框
        task_type: "classification" 或 "regression"
        save_dir: 保存目录
    """
    print("\n绘制性能对比柱状图...")
    
    # 设置颜色
    colors = sns.color_palette("Set3", n_colors=len(performance_df))
    
    # 确保字体设置生效
    plt.rcParams['font.sans-serif'] = matplotlib.rcParams['font.sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    if task_type == "classification":
        # AUC柱状图
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(performance_df['Model'], performance_df['AUC'], 
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        
        # 添加数值标签
        for i, (bar, value) in enumerate(zip(bars, performance_df['AUC'])):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel('AUC', fontsize=12, fontweight='bold')
        ax.set_title('模型AUC对比', fontsize=14, fontweight='bold', pad=15)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "bar_AUC.png"), dpi=300, bbox_inches='tight', facecolor='white')
        print(f"AUC柱状图已保存: bar_AUC.png")
        plt.close()
        
        # AUPRC柱状图
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(performance_df['Model'], performance_df['AUPRC'], 
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        
        # 添加数值标签
        for i, (bar, value) in enumerate(zip(bars, performance_df['AUPRC'])):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel('AUPRC', fontsize=12, fontweight='bold')
        ax.set_title('模型AUPRC对比', fontsize=14, fontweight='bold', pad=15)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "bar_AUPRC.png"), dpi=300, bbox_inches='tight', facecolor='white')
        print(f"AUPRC柱状图已保存: bar_AUPRC.png")
        plt.close()
    
    else:
        # R²柱状图
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(performance_df['Model'], performance_df['R²'], 
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        
        # 添加数值标签
        for i, (bar, value) in enumerate(zip(bars, performance_df['R²'])):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel('R²', fontsize=12, fontweight='bold')
        ax.set_title('模型R²对比', fontsize=14, fontweight='bold', pad=15)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "bar_R2.png"), dpi=300, bbox_inches='tight', facecolor='white')
        print(f"R²柱状图已保存: bar_R2.png")
        plt.close()


def generate_performance_table(y_test, all_predictions, task_type, save_path):
    """
    生成性能对比表格
    
    参数:
        y_test: 真实标签
        all_predictions: 所有模型的预测结果字典
        task_type: 任务类型
        save_path: 保存路径
    
    返回:
        performance_df: 性能数据框
    """
    print("\n生成性能对比表格...")
    
    model_names = {
        'clinical': 'Clinical Baseline',
        'protein': 'Proteomics',
        'microbe': 'Microbiome',
        'metabolomics': 'Metabolomics',
        'stacking': 'Stacking'
    }
    
    results = []
    
    for model_key, y_pred in all_predictions.items():
        if y_pred is not None and len(y_pred) == len(y_test):
            # 移除NaN值，计算有效样本数
            valid_mask = ~(np.isnan(y_test) | np.isnan(y_pred))
            y_test_clean = y_test[valid_mask]
            y_pred_clean = y_pred[valid_mask]
            
            if len(y_test_clean) > 0:
                metrics = calculate_metrics(y_test_clean, y_pred_clean, task_type)
                
                result = {
                    'Model': model_names.get(model_key, model_key),
                    'Sample_Size': len(y_test_clean)
                }
                result.update(metrics)
                results.append(result)
            else:
                print(f"警告: {model_key} 模型所有数据都包含NaN，跳过")
    
    performance_df = pd.DataFrame(results)
    
    # 格式化数值
    if task_type == "classification":
        performance_df['AUC'] = performance_df['AUC'].round(3)
        performance_df['AUPRC'] = performance_df['AUPRC'].round(3)
    else:
        performance_df['MSE'] = performance_df['MSE'].round(4)
        performance_df['R²'] = performance_df['R²'].round(3)
    
    # 保存
    performance_df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"性能表格已保存: {save_path}")
    
    # 打印表格
    print("\n" + "=" * 60)
    print("模型性能汇总")
    print("=" * 60)
    print(performance_df.to_string(index=False))
    
    return performance_df


# ==================== 主函数 ====================
def main(y_test=None, train_df=None, test_df=None, predictions_dict=None):
    """
    主函数
    
    参数:
        y_test: 测试集真实标签（必需）
        train_df: 训练集DataFrame（用于训练临床模型，必需）
        test_df: 测试集DataFrame（用于训练临床模型，必需）
        predictions_dict: 预测结果字典（可选，格式：{'protein': pred_protein, 'microbe': pred_microbe, ...}）
    """
    print("=" * 60)
    print("多组学模型对比可视化")
    print("=" * 60)
    
    # ========== 步骤1: 检查输入数据 ==========
    # 如果未提供y_test，尝试从结果文件加载
    if y_test is None:
        print("尝试从现有结果文件加载数据...")
        results_file = os.path.join("DM_三组学Stacking_results", "predictions_cv.csv")
        if os.path.exists(results_file):
            try:
                df_results = pd.read_csv(results_file)
                y_test = df_results['y_true'].values
                print(f"✓ 从 {results_file} 加载真实标签")
                
                if predictions_dict is None:
                    predictions_dict = {}
                if 'prob_clinical' in df_results.columns:
                    predictions_dict['clinical'] = df_results['prob_clinical'].values
                if 'prob_protein' in df_results.columns:
                    predictions_dict['protein'] = df_results['prob_protein'].values
                if 'prob_metabolomics' in df_results.columns:
                    predictions_dict['metabolomics'] = df_results['prob_metabolomics'].values
                if 'prob_microbiome' in df_results.columns:
                    predictions_dict['microbe'] = df_results['prob_microbiome'].values
                if 'prob_stacking' in df_results.columns:
                    predictions_dict['stacking'] = df_results['prob_stacking'].values
                if 'prob_clinical_lab' in df_results.columns:
                    predictions_dict['clinical_lab'] = df_results['prob_clinical_lab'].values
                
                print(f"✓ 加载了 {len(predictions_dict)} 个模型的预测结果")
            except Exception as e:
                print(f"✗ 加载失败: {e}")
                print("请提供 y_test 参数")
                return
        else:
            print(f"✗ 未找到结果文件: {results_file}")
            print("请提供 y_test 参数或先运行多组学预测DM_三组学Stacking.py")
            return
    
    # ========== 步骤2: 收集预测结果 ==========
    all_predictions, task_type = collect_predictions(y_test, predictions_dict)
    
    # ========== 步骤3: 训练临床基准模型（如果需要） ==========
    if 'clinical' not in all_predictions and train_df is not None and test_df is not None:
        print("\n训练临床基准模型...")
        
        # 提取临床协变量
        clinical_feats = [c for c in CLINICAL_COVARIATES if c in train_df.columns]
        if len(clinical_feats) == 0:
            print("警告: 未找到临床协变量，跳过临床基准模型")
        else:
            X_train_clinical = train_df[clinical_feats]
            X_test_clinical = test_df[clinical_feats]
            y_train = train_df['DM'].values if 'DM' in train_df.columns else train_df['y'].values
            
            pred_clinical = train_clinical_baseline(
                X_train_clinical, y_train, 
                X_test_clinical, y_test,
                task_type=task_type
            )
            all_predictions['clinical'] = pred_clinical
    
    # ========== 步骤4: 计算性能指标 ==========
    print("\n" + "=" * 60)
    print("计算模型性能指标")
    print("=" * 60)
    
    performance_df = generate_performance_table(
        y_test, all_predictions, task_type,
        os.path.join(OUTPUT_DIR, "performance_summary.csv")
    )
    
    # ========== 步骤5: 绘制图形 ==========
    print("\n" + "=" * 60)
    print("绘制可视化图形")
    print("=" * 60)
    
    if task_type == "classification":
        # ROC曲线
        plot_roc_curves(
            y_test, all_predictions,
            os.path.join(OUTPUT_DIR, "ROC_comparison.png")
        )
        
        # PRC曲线
        plot_prc_curves(
            y_test, all_predictions,
            os.path.join(OUTPUT_DIR, "PRC_comparison.png")
        )
        
        # 柱状图
        plot_bar_charts(performance_df, task_type, OUTPUT_DIR)
    else:
        # 回归任务：只绘制R²柱状图
        plot_bar_charts(performance_df, task_type, OUTPUT_DIR)
    
    print("\n" + "=" * 60)
    print("所有结果已保存至:", OUTPUT_DIR)
    print("=" * 60)
    print("\n生成的文件:")
    print("  - performance_summary.csv: 性能对比表格")
    if task_type == "classification":
        print("  - ROC_comparison.png: ROC曲线对比图")
        print("  - PRC_comparison.png: PRC曲线对比图")
        print("  - bar_AUC.png: AUC柱状图")
        print("  - bar_AUPRC.png: AUPRC柱状图")
    else:
        print("  - bar_R2.png: R²柱状图")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    """
    使用方式1: 从现有结果文件加载
    """
    # 尝试从现有结果文件加载
    results_file = os.path.join("DM_三组学Stacking_results", "predictions_cv.csv")
    
    if os.path.exists(results_file):
        print("从现有结果文件加载数据...")
        df_results = pd.read_csv(results_file)
        
        y_test = df_results['y_true'].values
        
        predictions_dict = {}
        if 'prob_clinical' in df_results.columns:
            predictions_dict['clinical'] = df_results['prob_clinical'].values
        if 'prob_protein' in df_results.columns:
            predictions_dict['protein'] = df_results['prob_protein'].values
        if 'prob_metabolomics' in df_results.columns:
            predictions_dict['metabolomics'] = df_results['prob_metabolomics'].values
        if 'prob_microbiome' in df_results.columns:
            predictions_dict['microbe'] = df_results['prob_microbiome'].values
        if 'prob_stacking' in df_results.columns:
            predictions_dict['stacking'] = df_results['prob_stacking'].values
        if 'prob_clinical_lab' in df_results.columns:
            predictions_dict['clinical_lab'] = df_results['prob_clinical_lab'].values
        
        main(y_test=y_test, predictions_dict=predictions_dict)
    
    else:
        print("=" * 60)
        print("使用说明")
        print("=" * 60)
        print("""
        方式1: 从现有结果文件加载（自动检测）
            - 脚本会自动查找 DM_三组学Stacking_results/predictions_cv.csv
        
        方式2: 手动提供数据
            main(
                y_test=y_test,                    # 测试集真实标签（必需）
                train_df=train_df,                # 训练集DataFrame（用于训练临床模型）
                test_df=test_df,                  # 测试集DataFrame（用于训练临床模型）
                predictions_dict={                # 预测结果字典（可选）
                    'protein': pred_protein,
                    'microbe': pred_microbe,
                    'metabolomics': pred_metab,
                    'stacking': pred_stack
                }
            )
        
        方式3: 在脚本中直接定义变量
            - 定义 y_test, pred_protein, pred_microbe, pred_metab, pred_stack
            - 脚本会自动检测这些变量
        """)
        
        # 示例：如果变量已在全局命名空间定义
        try:
            import __main__
            if 'y_test' in vars(__main__):
                y_test = vars(__main__)['y_test']
                main(y_test=y_test)
            else:
                print("\n请提供 y_test 或运行包含预测结果的脚本")
        except:
            print("\n请提供 y_test 或运行包含预测结果的脚本")

