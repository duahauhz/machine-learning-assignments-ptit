import os
import sys
import numpy as np

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.logger import get_logger
from src.data_pipeline import load_and_clean_data, chronological_split, CustomStandardScaler
from src.math_engine import (
    add_intercept,
    compute_hessian,
    compute_lipschitz_constant,
    compute_condition_number
)

def test_hessian_psd():
    logger = get_logger("test_hessian_psd", log_file="logs/unit_tests.log")
    logger.info("=== BẮT ĐẦU KIỂM THỬ: HESSIAN POSITIVE DEFINITE (TÍNH LỒI NGHIÊM NGẶT) ===")

    data_path = os.path.join(os.path.dirname(__file__), '..', 'OnlineNewsPopularity', 'OnlineNewsPopularity.csv')
    X_df, y_raw, feature_names = load_and_clean_data(data_path)
    
    # 1. Kiểm thử trên Tập huấn luyện chuẩn (Train Split N=31,715, d=55 -> d+1=56 tham số)
    logger.info("--- 1. Kiểm thử trên Tập Huấn Luyện Chuẩn (Train Set N=31,715) ---")
    X_train_raw, _, _, _ = chronological_split(X_df.values, y_raw, train_ratio=0.8)
    scaler_train = CustomStandardScaler()
    X_train_z = scaler_train.fit_transform(X_train_raw)
    X_train_ext = add_intercept(X_train_z)

    H_train = compute_hessian(X_train_ext)
    eigs_train = np.linalg.eigvalsh(H_train)
    lmin_train = float(np.min(eigs_train))
    lmax_train = float(np.max(eigs_train))
    L_train, eta_max_train = compute_lipschitz_constant(X_train_ext)
    kappa_train, _, _ = compute_condition_number(X_train_ext)

    logger.info(f"Train Hessian shape: {H_train.shape}")
    logger.info(f"Train lambda_min: {lmin_train:.6e}")
    logger.info(f"Train lambda_max (Lipschitz L): {lmax_train:.6f}")
    logger.info(f"Train eta_max = 2/L: {eta_max_train:.6f}")
    logger.info(f"Train kappa(H): {kappa_train:.2f}")

    # 2. Kiểm thử trên Toàn bộ Tập Dữ Liệu (Full Dataset N=39,644) để đối chiếu
    logger.info("--- 2. Kiểm thử trên Toàn bộ Dữ liệu (Full Dataset N=39,644) ---")
    scaler_full = CustomStandardScaler()
    X_full_z = scaler_full.fit_transform(X_df.values)
    X_full_ext = add_intercept(X_full_z)

    H_full = compute_hessian(X_full_ext)
    eigs_full = np.linalg.eigvalsh(H_full)
    lmin_full = float(np.min(eigs_full))
    lmax_full = float(np.max(eigs_full))
    L_full, eta_max_full = compute_lipschitz_constant(X_full_ext)
    kappa_full, _, _ = compute_condition_number(X_full_ext)

    logger.info(f"Full Hessian shape: {H_full.shape}")
    logger.info(f"Full lambda_min: {lmin_full:.6e}")
    logger.info(f"Full lambda_max (Lipschitz L): {lmax_full:.6f}")
    logger.info(f"Full eta_max = 2/L: {eta_max_full:.6f}")
    logger.info(f"Full kappa(H): {kappa_full:.2f}")

    # Tiêu chuẩn nghiệm thu: lambda_min > 0 trên cả 2 ma trận
    pass_train = lmin_train > 0
    pass_full = lmin_full > 0

    if pass_train and pass_full:
        logger.info(f"[PASS] Ma trận Hessian Xác định dương (H > 0) trên cả Train ({lmin_train:.4e}) và Full ({lmin_full:.4e}). Hàm Loss lồi chặt toàn cục!")
        print(f"[PASS] Hessian Positive Definite PASSED! Train lambda_min = {lmin_train:.4e} > 0, Full lambda_min = {lmin_full:.4e} > 0")
        return True
    else:
        logger.error(f"[FAIL] Hessian không xác định dương! Train lmin: {lmin_train}, Full lmin: {lmin_full}")
        raise AssertionError("Hessian không thỏa mãn điều kiện xác định dương!")

if __name__ == "__main__":
    test_hessian_psd()
