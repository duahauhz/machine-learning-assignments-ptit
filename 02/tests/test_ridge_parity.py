import numpy as np
from src.regularization import CustomRidgeRegression
from src.logger import get_logger

def test_ridge_parity():
    """
    Kiểm thử độ tương đương giữa nghiệm Eigendecomposition Closed-form và Ridge Gradient Descent.
    Tiêu chuẩn nghiệm thu: Sai số tương đối ||w_closed - w_GD|| / ||w_closed|| < 10^-5 (PASS).
    """
    logger = get_logger("unit_tests", log_file="logs/unit_tests.log")
    logger.info("--> Chạy Test 2: test_ridge_parity...")

    np.random.seed(42)
    N, M = 500, 20
    X = np.random.randn(N, M)
    true_w = np.random.randn(M)
    y = np.dot(X, true_w) + 0.5 * np.random.randn(N)

    lam = 0.5

    # 1. Closed-form Ridge (Eigendecomposition)
    ridge_cf = CustomRidgeRegression(alpha=lam)
    ridge_cf.fit(X, y)
    w_cf = ridge_cf.coef_

    # 2. Ridge Gradient Descent trên dữ liệu centered
    X_c = X - np.mean(X, axis=0)
    y_c = y - np.mean(y)

    # L Lipschitz của hàm mục tiêu L(w) = (1/N) ||y_c - X_c w||_2^2 + lam ||w||_2^2
    # H = (2/N) X_c^T X_c + 2 lam I
    # L_lip = (2/N) * sigma_max(X_c)^2 + 2 * lam
    s_max = np.linalg.svd(X_c, compute_uv=False)[0]
    L_lip = (2.0 / N) * (s_max ** 2) + 2.0 * lam
    eta = 1.0 / L_lip  # Learning rate tối ưu

    w_gd = np.zeros(M, dtype=np.float64)
    for _ in range(5000):
        # Grad = -(2/N) X_c^T (y_c - X_c w) + 2 lam w
        grad = -(2.0 / N) * np.dot(X_c.T, (y_c - np.dot(X_c, w_gd))) + 2.0 * lam * w_gd
        w_gd -= eta * grad

    rel_error = np.linalg.norm(w_cf - w_gd) / np.linalg.norm(w_cf)
    logger.info(f"Sai số tương đối giữa Ridge Closed-form và Ridge GD: {rel_error:.2e}")

    assert rel_error < 1e-5, f"Sai số tương đối vượt ngưỡng: {rel_error}"
    logger.info("PASS: test_ridge_parity hoàn toàn chính xác!")

if __name__ == "__main__":
    test_ridge_parity()
