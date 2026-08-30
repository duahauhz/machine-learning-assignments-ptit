import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.logger import get_logger
from src.data_pipeline import (
    load_and_clean_data,
    chronological_split,
    apply_target_transform,
    inverse_target_transform,
    CustomStandardScaler,
    CustomMinMaxScaler
)
from src.math_engine import (
    add_intercept,
    compute_condition_number,
    compute_regression_metrics
)
from src.closed_form import solve_svd

def run_experiment_1():
    logger = get_logger("exp1_data_and_scaling", log_file="logs/experiments.log")
    logger.info("================================================================================")
    logger.info("BẮT ĐẦU THỰC NGHIỆM 1: KHẢO SÁT BIỂU DIỄN DỮ LIỆU & THANG ĐO ĐẶC TRƯNG")
    logger.info("================================================================================")

    # 1. Đọc và làm sạch dữ liệu
    data_path = os.path.join(os.path.dirname(__file__), '..', 'OnlineNewsPopularity', 'OnlineNewsPopularity.csv')
    X_df, y_series, feature_names = load_and_clean_data(data_path)
    
    logger.info(f"Dữ liệu gốc sau khi làm sạch: {X_df.shape[0]} dòng, {X_df.shape[1]} đặc trưng.")
    logger.info(f"Đã loại bỏ metadata ('url', 'timedelta') và bẫy biến giả ('weekday_is_sunday').")

    # Lưu danh sách tên đặc trưng
    processed_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    with open(os.path.join(processed_dir, 'feature_names.json'), 'w', encoding='utf-8') as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)

    # 2. Phân chia theo dòng thời gian (Chronological Split: 80% Train, 20% Test)
    X_raw = X_df.values
    y_raw = y_series.values
    
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = chronological_split(X_raw, y_raw, train_ratio=0.8)
    logger.info(f"Chronological Split: Train = {X_train_raw.shape[0]} mẫu, Test = {X_test_raw.shape[0]} mẫu.")

    # 3. Biến đổi Log mục tiêu: z = ln(1 + y)
    y_train_log = apply_target_transform(y_train_raw)
    y_test_log = apply_target_transform(y_test_raw)

    # 4. Chuẩn hóa đặc trưng bằng Z-score
    scaler_z = CustomStandardScaler()
    X_train_z = scaler_z.fit_transform(X_train_raw)
    X_test_z = scaler_z.transform(X_test_raw)

    # Lưu dữ liệu đã xử lý để tái sử dụng
    np.save(os.path.join(processed_dir, 'X_train.npy'), X_train_z)
    np.save(os.path.join(processed_dir, 'X_test.npy'), X_test_z)
    np.save(os.path.join(processed_dir, 'y_train.npy'), y_train_log)
    np.save(os.path.join(processed_dir, 'y_test.npy'), y_test_log)

    # Lưu thêm dữ liệu Raw (chưa chuẩn hóa) để thực nghiệm so sánh ở Exp2
    np.save(os.path.join(processed_dir, 'X_train_raw.npy'), X_train_raw)
    np.save(os.path.join(processed_dir, 'X_test_raw.npy'), X_test_raw)
    np.save(os.path.join(processed_dir, 'y_train_raw.npy'), y_train_raw)
    np.save(os.path.join(processed_dir, 'y_test_raw.npy'), y_test_raw)
    logger.info(f"Đã lưu các ma trận đã xử lý chuẩn vào thư mục: {processed_dir}")

    # =========================================================================
    # A. KHẢO SÁT 1: TÁC ĐỘNG CỦA BIẾN ĐỔI LOG ĐỐI VỚI PHẦN DƯ
    # =========================================================================
    logger.info("--- Khảo sát 1: So sánh phân phối phần dư (Raw Target vs. Log Target) ---")

    # Fit mô hình OLS trên Raw Target
    w_raw_target = solve_svd(X_train_z, y_train_raw, fit_intercept=True)
    X_train_ext = add_intercept(X_train_z)
    y_pred_train_raw = np.dot(X_train_ext, w_raw_target)
    res_raw = y_train_raw - y_pred_train_raw

    # Fit mô hình OLS trên Log Target
    w_log_target = solve_svd(X_train_z, y_train_log, fit_intercept=True)
    z_pred_train = np.dot(X_train_ext, w_log_target)
    res_log = y_train_log - z_pred_train

    # Đo độ lệch (Skewness) và độ nhọn (Kurtosis) của phần dư
    skew_raw, kurt_raw = float(stats.skew(res_raw)), float(stats.kurtosis(res_raw))
    skew_log, kurt_log = float(stats.skew(res_log)), float(stats.kurtosis(res_log))
    logger.info(f"Phần dư dữ liệu Raw: Skewness = {skew_raw:.2f}, Kurtosis = {kurt_raw:.2f}")
    logger.info(f"Phần dư sau Log-transform: Skewness = {skew_log:.2f}, Kurtosis = {kurt_log:.2f}")

    # Vẽ hình 1: Residuals Distribution & Q-Q Plot
    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
    tables_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'tables')
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    plt.subplots_adjust(hspace=0.3, wspace=0.25)

    # 1. Histogram Raw Residuals (cắt 99% để quan sát)
    res_raw_clipped = np.clip(res_raw, np.percentile(res_raw, 1), np.percentile(res_raw, 99))
    axes[0, 0].hist(res_raw_clipped, bins=60, color='#e74c3c', alpha=0.75, edgecolor='black', density=True)
    axes[0, 0].set_title(f"A. Phân phối phần dư - Mục tiêu gốc (Raw Target)\nSkewness = {skew_raw:.2f}, Kurtosis = {kurt_raw:.2f}", fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel("Phần dư (Residuals = y - y_hat)")
    axes[0, 0].set_ylabel("Mật độ xác suất")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Q-Q Plot Raw Residuals
    stats.probplot(res_raw_clipped, dist="norm", plot=axes[0, 1])
    axes[0, 1].get_lines()[0].set_markerfacecolor('#e74c3c')
    axes[0, 1].get_lines()[0].set_markeredgecolor('#c0392b')
    axes[0, 1].get_lines()[0].set_markersize(3.0)
    axes[0, 1].get_lines()[1].set_color('black')
    axes[0, 1].set_title("B. Normal Q-Q Plot - Mục tiêu gốc", fontsize=11, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Histogram Log Residuals
    axes[1, 0].hist(res_log, bins=60, color='#2980b9', alpha=0.75, edgecolor='black', density=True)
    mu_log, std_log = np.mean(res_log), np.std(res_log)
    x_grid = np.linspace(mu_log - 4*std_log, mu_log + 4*std_log, 200)
    axes[1, 0].plot(x_grid, stats.norm.pdf(x_grid, mu_log, std_log), 'r--', lw=2, label=r'Phân phối chuẩn $\mathcal{N}(0, \sigma^2)$')
    axes[1, 0].set_title(f"C. Phân phối phần dư - Biến đổi Log z = ln(1+y)\nSkewness = {skew_log:.2f}, Kurtosis = {kurt_log:.2f}", fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel(r"Phần dư trên thang Log ($r = z - \hat{z}$)")
    axes[1, 0].set_ylabel("Mật độ xác suất")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Q-Q Plot Log Residuals
    stats.probplot(res_log, dist="norm", plot=axes[1, 1])
    axes[1, 1].get_lines()[0].set_markerfacecolor('#2980b9')
    axes[1, 1].get_lines()[0].set_markeredgecolor('#1f618d')
    axes[1, 1].get_lines()[0].set_markersize(3.0)
    axes[1, 1].get_lines()[1].set_color('black')
    axes[1, 1].set_title("D. Normal Q-Q Plot - Biến đổi Log", fontsize=11, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    fig_path_1 = os.path.join(fig_dir, '01_residuals_distribution_raw_vs_log.png')
    plt.savefig(fig_path_1, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu biểu đồ phần dư vào: {fig_path_1}")

    # =========================================================================
    # B. KHẢO SÁT 2: TÁC ĐỘNG CỦA THANG ĐO ĐẶC TRƯNG LÊN SỐ ĐIỀU KIỆN KAPPA
    # =========================================================================
    logger.info("--- Khảo sát 2: Số điều kiện kappa của ma trận Hessian theo thang đo ---")

    # 1. Raw features (không chuẩn hóa)
    X_raw_ext = add_intercept(X_train_raw)
    kappa_raw, lmin_raw, lmax_raw = compute_condition_number(X_raw_ext)

    # 2. Min-Max Scaling [0, 1]
    scaler_mm = CustomMinMaxScaler()
    X_mm = scaler_mm.fit_transform(X_train_raw)
    X_mm_ext = add_intercept(X_mm)
    kappa_mm, lmin_mm, lmax_mm = compute_condition_number(X_mm_ext)

    # 3. Standardization (Z-score)
    kappa_z, lmin_z, lmax_z = compute_condition_number(X_train_ext)

    scaling_df = pd.DataFrame({
        'Thang_Do': ['Không chuẩn hóa (Raw)', 'Min-Max Scaling [0, 1]', 'Standardization (Z-score)'],
        'Lambda_Min': [lmin_raw, lmin_mm, lmin_z],
        'Lambda_Max': [lmax_raw, lmax_mm, lmax_z],
        'So_Dieu_Kien_Kappa': [kappa_raw, kappa_mm, kappa_z],
        'Danh_Gia_Hoi_Tu': [
            'Hệ điều kiện rất xấu (kappa >> 10^8) -> GD rung lắc dữ dội, không thể chọn learning rate chung',
            'Cải thiện đáng kể, nhưng các đặc trưng thưa vẫn có gradient chênh lệch',
            'Tối ưu nhất (kappa nhỏ nhất) -> Mặt cong tròn đều, GD hội tụ nhanh theo đường thẳng'
        ]
    })
    
    scaling_table_path = os.path.join(tables_dir, 'scaling_condition_numbers.csv')
    scaling_df.to_csv(scaling_table_path, index=False, encoding='utf-8-sig')
    logger.info(f"Bảng số điều kiện:\n{scaling_df[['Thang_Do', 'So_Dieu_Kien_Kappa']]}")
    logger.info(f"Đã lưu bảng số điều kiện vào: {scaling_table_path}")
    logger.info("HOÀN THÀNH THỰC NGHIỆM 1 THÀNH CÔNG!")

if __name__ == "__main__":
    run_experiment_1()
