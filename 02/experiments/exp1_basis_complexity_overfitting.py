import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List

from src.logger import get_logger
from src.data_pipeline import load_and_clean_data, chronological_split, apply_target_transform, CustomStandardScaler
from src.basis_expansion import CustomBasisExpansion
from src.regularization import CustomOLS
from src.math_engine import compute_regression_metrics

def run_experiment_1():
    """
    Thực nghiệm 1: Khảo sát 4 cấp độ phức tạp của Không gian Cơ sở trên OLS
    Mục đích: Chứng minh hiện tượng Overfitting khi tăng số chiều không có Regularization.
    Đầu ra:
    - Bảng: reports/tables/basis_complexity_comparison.csv
    - Hình: reports/figures/01_basis_complexity_overfitting_curve.png
    """
    logger = get_logger("experiments", log_file="logs/experiments.log")
    logger.info("=" * 80)
    logger.info("BẮT ĐẦU THỰC NGHIỆM 1: BASIS COMPLEXITY & OVERFITTING TRÊN OLS")
    logger.info("=" * 80)

    data_path = os.path.join("data", "raw", "OnlineNewsPopularity.csv")
    X_df, y_raw, feature_cols = load_and_clean_data(data_path)
    y_log = apply_target_transform(y_raw.values)
    X_raw = X_df.values

    # Chronological Split (80/20)
    X_train_raw, X_test_raw, y_train, y_test = chronological_split(X_raw, y_log, train_ratio=0.8)
    logger.info(f"Kích thước tập Train: {X_train_raw.shape}, Tập Test: {X_test_raw.shape}")

    levels = [0, 1, 2, 3]
    level_names = ["Level 0 (Linear Baseline)", "Level 1 (Domain Interactions)", "Level 2 (Filtered Quadratic)", "Level 3 (Full Poly Pruned)"]
    results = []

    for lvl, name in zip(levels, level_names):
        logger.info(f"--- Đang huấn luyện OLS trên {name} ---")
        be = CustomBasisExpansion(level=lvl)
        Phi_train = be.fit_transform(X_train_raw, feature_cols)
        Phi_test = be.transform(X_test_raw)
        
        # Chuẩn hóa Z-score
        scaler = CustomStandardScaler()
        Phi_train_scaled = scaler.fit_transform(Phi_train)
        Phi_test_scaled = scaler.transform(Phi_test)
        
        dim = Phi_train_scaled.shape[1]
        logger.info(f"Số chiều đặc trưng M: {dim}")

        # Huấn luyện OLS
        ols = CustomOLS()
        ols.fit(Phi_train_scaled, y_train)

        train_preds = ols.predict(Phi_train_scaled)
        test_preds = ols.predict(Phi_test_scaled)

        train_m = compute_regression_metrics(y_train, train_preds, is_log_scale=True)
        test_m = compute_regression_metrics(y_test, test_preds, is_log_scale=True)

        logger.info(f"[{name}] Train R2: {train_m['R2']:.4f}, Test R2: {test_m['R2']:.4f} | Train RMSE: {train_m['RMSE']:.4f}, Test RMSE: {test_m['RMSE']:.4f}")

        results.append({
            "Level": lvl,
            "Level_Name": name,
            "Num_Features": dim,
            "Train_R2": train_m["R2"],
            "Test_R2": test_m["R2"],
            "Train_RMSE": train_m["RMSE"],
            "Test_RMSE": test_m["RMSE"],
            "Train_MAE": train_m["MAE"],
            "Test_MAE": test_m["MAE"],
            "R2_Gap": train_m["R2"] - test_m["R2"]
        })

    df_results = pd.DataFrame(results)
    os.makedirs(os.path.join("reports", "tables"), exist_ok=True)
    csv_path = os.path.join("reports", "tables", "basis_complexity_comparison.csv")
    df_results.to_csv(csv_path, index=False)
    logger.info(f"Đã lưu kết quả thực nghiệm 1 vào: {csv_path}")

    # Vẽ đồ thị 01_basis_complexity_overfitting_curve.png
    os.makedirs(os.path.join("reports", "figures"), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Subplot 1: R^2 Score qua các cấp độ
    dims = [r["Num_Features"] for r in results]
    lvl_labels = [f"L{r['Level']}\n(d={r['Num_Features']})" for r in results]
    train_r2 = [r["Train_R2"] for r in results]
    test_r2 = [r["Test_R2"] for r in results]

    ax1.plot(lvl_labels, train_r2, marker='o', linewidth=2.5, color='#1f77b4', label='Train $R^2$ (Fit)')
    ax1.plot(lvl_labels, test_r2, marker='s', linewidth=2.5, color='#d62728', label='Test $R^2$ (Generalization)')
    ax1.set_title("Đánh Đổi Bias-Variance: $R^2$ Score Theo Cấp Độ Cơ Sở", fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("Cấp độ Không gian Cơ sở (Số chiều M)", fontsize=10, fontweight='bold')
    ax1.set_ylabel("$R^2$ Score", fontsize=10, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.9)

    # Subplot 2: RMSE qua các cấp độ
    train_rmse = [r["Train_RMSE"] for r in results]
    test_rmse = [r["Test_RMSE"] for r in results]

    ax2.plot(lvl_labels, train_rmse, marker='o', linewidth=2.5, color='#2ca02c', label='Train RMSE')
    ax2.plot(lvl_labels, test_rmse, marker='s', linewidth=2.5, color='#ff7f0e', label='Test RMSE')
    ax2.set_title("Đánh Đổi Bias-Variance: RMSE Theo Cấp Độ Cơ Sở", fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Cấp độ Không gian Cơ sở (Số chiều M)", fontsize=10, fontweight='bold')
    ax2.set_ylabel("RMSE (Thang Log)", fontsize=10, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9)

    plt.tight_layout()
    fig_path = os.path.join("reports", "figures", "01_basis_complexity_overfitting_curve.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu biểu đồ thực nghiệm 1 vào: {fig_path}")

    logger.info("HOÀN THÀNH THỰC NGHIỆM 1 THÀNH CÔNG!\n")
    return df_results

if __name__ == "__main__":
    run_experiment_1()
