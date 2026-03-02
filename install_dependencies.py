# ==============================
# 安装本项目所有需要的依赖包
# ==============================

import sys
import subprocess


def install(package):
    """安装指定的包"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ {package} 安装成功")
    except subprocess.CalledProcessError:
        print(f"✗ {package} 安装失败")
        return False
    return True


def main():
    """主函数：安装所有依赖包"""
    print("开始安装依赖包...\n")
    
    # --- 基础科学计算 ---
    print("【基础科学计算】")
    install("numpy")
    install("pandas")
    install("scipy")
    print()
    
    # --- 机器学习 ---
    print("【机器学习】")
    install("scikit-learn")
    install("lightgbm")
    install("optuna")
    print()
    
    # --- 统计建模（用于 logistic + stepwise AIC）---
    print("【统计建模】")
    install("statsmodels")
    print()
    
    # --- 绘图 ---
    print("【绘图】")
    install("matplotlib")
    install("seaborn")
    print()
    
    # --- Excel 读取 ---
    print("【Excel 读取】")
    install("openpyxl")
    print()
    
    print("=" * 50)
    print("全部依赖已成功安装！")
    print("=" * 50)


if __name__ == "__main__":
    main()

