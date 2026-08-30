import os
import sys
import numpy as np

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.logger import get_logger
from src.data_pipeline import load_and_clean_data, chronological_split, apply_target_transform, CustomStandardScaler
from src.math_engine import (
    add_intercept,
    compute_analytical_gradient,
    compute_numerical_gradient
)

def test_gradient_check():
    logger = get_logger("test_gradient_check", log_file="logs/unit_tests.log")
    logger.info("=== BẮT ĐẦU KIỂM THỬ: GRADIENT CHECK (SAI PHÂN HỮU HẠN) ===")

    # =========================================================================
    # PHẦN 1: KIỂM THỬ TRÊN DỮ LIỆU TỔNG HỢP (SYNTHETIC DATA)
    # =========================================================================
    logger.info("--- 1. Kiểm thử trên Dữ liệu Tổng hợp (Synthetic N=500, d=20) ---")
    np.random.seed(42)
    N_syn, d_syn = 500, 20
    X_raw = np.random.randn(N_syn, d_syn)
    X_syn = add_intercept(X_raw)
    true_w = np.random.randn(d_syn + 1)
    y_syn = np.dot(X_syn, true_w) + np.random.randn(N_syn) * 0.1
    w_test_syn = np.random.randn(d_syn + 1)

    grad_ana_syn = compute_analytical_gradient(X_syn, w_test_syn, y_syn)
    grad_num_syn = compute_numerical_gradient(X_syn, w_test_syn, y_syn, eps=1e-5)

    num_syn = np.linalg.norm(grad_ana_syn - grad_num_syn)
    den_syn = np.linalg.norm(grad_ana_syn) + np.linalg.norm(grad_num_syn)
    rel_diff_syn = num_syn / (den_syn + 1e-15)

    logger.info(f"Synthetic - Chuẩn sai số tuyệt đối ||grad_ana - grad_num||: {num_syn:.4e}")
    logger.info(f"Synthetic - Sai số tương đối (Relative Difference): {rel_diff_syn:.4e}")

    # =========================================================================
    # PHẦN 2: KIỂM THỬ TRÊN DỮ LIỆU THỰC TẾ (REAL ONLINENEWS DATASET N=31,715, d=55)
    # =========================================================================
    logger.info("--- 2. Kiểm thử trên Dữ liệu Thực tế (OnlineNews Train Set N=31,715, d=55) ---")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'OnlineNewsPopularity', 'OnlineNewsPopularity.csv')
    X_df, y_raw, _ = load_and_clean_data(data_path)
    X_train_raw, _, y_train_raw, _ = chronological_split(X_df.values, y_raw, train_ratio=0.8)
    y_train_log = apply_target_transform(y_train_raw)

    scaler = CustomStandardScaler()
    X_train_z = scaler.fit_transform(X_train_raw)
    X_train_ext = add_intercept(X_train_z)

    # Khởi tạo vector trọng số ngẫu nhiên có hạt giống cố định
    rng = np.random.RandomState(42)
    w_test_real = rng.randn(X_train_ext.shape[1])

    grad_ana_real = compute_analytical_gradient(X_train_ext, w_test_real, y_train_log)
    grad_num_real = compute_numerical_gradient(X_train_ext, w_test_real, y_train_log, eps=1e-5)

    num_real = np.linalg.norm(grad_ana_real - grad_num_real)
    den_real = np.linalg.norm(grad_ana_real) + np.linalg.norm(grad_num_real)
    rel_diff_real = num_real / (den_real + 1e-15)

    logger.info(f"Real Data - Chuẩn sai số tuyệt đối ||grad_ana - grad_num||: {num_real:.4e}")
    logger.info(f"Real Data - Sai số tương đối (Relative Difference): {rel_diff_real:.4e}")

    tolerance = 1e-7
    pass_syn = rel_diff_syn < tolerance
    pass_real = rel_diff_real < tolerance

    if pass_syn and pass_real:
        logger.info(f"[PASS] Gradient Check thành công trên cả Synthetic ({rel_diff_syn:.4e}) và Real Data ({rel_diff_real:.4e}) < {tolerance:.1e}")
        print(f"[PASS] Gradient Check PASSED! Synthetic: {rel_diff_syn:.4e}, Real Data: {rel_diff_real:.4e}")
        return True
    else:
        logger.error(f"[FAIL] Gradient Check thất bại! Synthetic: {rel_diff_syn:.4e}, Real: {rel_diff_real:.4e}")
        raise AssertionError("Gradient Check thất bại!")

if __name__ == "__main__":
    test_gradient_check()
