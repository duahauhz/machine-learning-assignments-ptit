import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.logger import get_logger
from src.data_pipeline import load_and_clean_data, chronological_split, apply_target_transform, CustomStandardScaler
from src.basis_expansion import CustomBasisExpansion
from src.xai_regularization import compute_ridge_path, compute_lasso_path
from src.regularization import CustomElasticNet

def run_experiment_2():
    """
    Thực nghiệm 2: Khảo sát Đường đi Điều chuẩn (Regularization Paths) của Ridge, LASSO & Elastic Net
    Mục đích: Minh chứng trực quan sự khác biệt cốt lõi giữa L2 Shrinkage (co dần về 0) và L1 Sparsity (triệt tiêu về 0).
    Đầu ra:
    - Hình: reports/figures/02_regularization_paths_ridge_lasso.png
    """
    logger = get_logger("experiments", log_file="logs/experiments.log")
    logger.info("=" * 80)
    logger.info("BẮT ĐẦU THỰC NGHIỆM 2: REGULARIZATION PATHS (RIDGE vs LASSO vs ELASTIC NET)")
    logger.info("=" * 80)

    data_path = os.path.join("data", "raw", "OnlineNewsPopularity.csv")
    X_df, y_raw, feature_cols = load_and_clean_data(data_path)
    y_log = apply_target_transform(y_raw.values)
    X_raw = X_df.values

    # Chronological Split
    X_train_raw, _, y_train, _ = chronological_split(X_raw, y_log, train_ratio=0.8)

    # Sử dụng Level 1 để trực quan hóa đẹp và rõ ràng đường đi của các tương tác quan trọng
    be = CustomBasisExpansion(level=1)
    Phi_train = be.fit_transform(X_train_raw, feature_cols)
    feature_names = be.feature_names_out_
    
    scaler = CustomStandardScaler()
    Phi_train_scaled = scaler.fit_transform(Phi_train)

    N, M = Phi_train_scaled.shape
    logger.info(f"Huấn luyện Paths trên không gian Level 1 (N={N}, M={M})")

    # Dải siêu tham số lambda (alpha) từ 10^-3 đến 10^3
    alphas = np.logspace(-3, 3, 60)

    # 1. Ridge Path
    logger.info("Đang tính Ridge Regularization Path...")
    W_ridge = compute_ridge_path(Phi_train_scaled, y_train, alphas)

    # 2. LASSO Path (Warm-start)
    logger.info("Đang tính LASSO Regularization Path...")
    sorted_alphas, W_lasso = compute_lasso_path(Phi_train_scaled, y_train, alphas, max_iter=800, tol=1e-4)

    # 3. Elastic Net Path (alpha_l1 = 0.5)
    logger.info("Đang tính Elastic Net Regularization Path (l1_ratio=0.5)...")
    W_enet = []
    current_w = None
    for a in sorted_alphas:
        enet = CustomElasticNet(alpha=a, l1_ratio=0.5, max_iter=800, tol=1e-4)
        enet.fit(Phi_train_scaled, y_train, init_w=current_w)
        current_w = enet.coef_.copy()
        W_enet.append(current_w)
    W_enet = np.array(W_enet)

    # Vẽ biểu đồ 3 panels
    os.makedirs(os.path.join("reports", "figures"), exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)

    # Panel 1: Ridge Path
    for j in range(M):
        ax1.plot(alphas, W_ridge[:, j], linewidth=1.0, alpha=0.7)
    ax1.set_xscale('log')
    ax1.set_title("Ridge Regression ($L_2$ Co Nhỏ / Shrinkage)", fontsize=11, fontweight='bold', pad=10)
    ax1.set_xlabel("Cường độ phạt $\\lambda$ (Log Scale)", fontsize=10, fontweight='bold')
    ax1.set_ylabel("Hệ số trọng số $w_j$", fontsize=10, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.axhline(0, color='black', linestyle=':', linewidth=0.8)

    # Panel 2: LASSO Path
    for j in range(M):
        ax2.plot(sorted_alphas, W_lasso[:, j], linewidth=1.0, alpha=0.7)
    ax2.set_xscale('log')
    ax2.set_title("LASSO Regression ($L_1$ Triệt Tiêu / Sparsity)", fontsize=11, fontweight='bold', pad=10)
    ax2.set_xlabel("Cường độ phạt $\\lambda$ (Log Scale)", fontsize=10, fontweight='bold')
    ax2.set_ylabel("Hệ số trọng số $w_j$", fontsize=10, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.axhline(0, color='black', linestyle=':', linewidth=0.8)

    # Panel 3: Elastic Net Path
    for j in range(M):
        ax3.plot(sorted_alphas, W_enet[:, j], linewidth=1.0, alpha=0.7)
    ax3.set_xscale('log')
    ax3.set_title("Elastic Net ($L_1 + L_2$, Ratio = 0.5)", fontsize=11, fontweight='bold', pad=10)
    ax3.set_xlabel("Cường độ phạt $\\lambda$ (Log Scale)", fontsize=10, fontweight='bold')
    ax3.set_ylabel("Hệ số trọng số $w_j$", fontsize=10, fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.5)
    ax3.axhline(0, color='black', linestyle=':', linewidth=0.8)

    plt.tight_layout()
    fig_path = os.path.join("reports", "figures", "02_regularization_paths_ridge_lasso.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu biểu đồ thực nghiệm 2 vào: {fig_path}")

    logger.info("HOÀN THÀNH THỰC NGHIỆM 2 THÀNH CÔNG!\n")

if __name__ == "__main__":
    run_experiment_2()
