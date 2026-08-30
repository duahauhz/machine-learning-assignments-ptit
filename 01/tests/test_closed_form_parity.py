import os
import sys
import numpy as np

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.logger import get_logger
from src.closed_form import solve_normal_equation, solve_qr, solve_svd
from src.linear_regression import CustomLinearRegression
from src.math_engine import add_intercept

def test_closed_form_parity():
    logger = get_logger("test_closed_form_parity", log_file="logs/unit_tests.log")
    logger.info("=== BẮT ĐẦU KIỂM THỬ: CLOSED-FORM SOLVERS PARITY & GD CONVERGENCE ===")

    np.random.seed(42)
    N, d = 1000, 10
    X = np.random.randn(N, d)
    true_w = np.random.randn(d + 1)
    X_ext = add_intercept(X)
    y = np.dot(X_ext, true_w) + np.random.randn(N) * 0.05

    # 1. Giải bằng Normal Equation, QR, và SVD
    w_ne = solve_normal_equation(X, y, fit_intercept=True)
    w_qr = solve_qr(X, y, fit_intercept=True)
    w_svd = solve_svd(X, y, fit_intercept=True)

    diff_qr_svd = np.linalg.norm(w_qr - w_svd)
    diff_ne_svd = np.linalg.norm(w_ne - w_svd)

    logger.info(f"Độ lệch ||w_QR - w_SVD||: {diff_qr_svd:.4e}")
    logger.info(f"Độ lệch ||w_NormalEq - w_SVD||: {diff_ne_svd:.4e}")

    assert diff_qr_svd < 1e-8, f"QR và SVD không khớp: {diff_qr_svd}"
    assert diff_ne_svd < 1e-8, f"Normal Equation và SVD không khớp: {diff_ne_svd}"
    logger.info("[PASS] Ba phương pháp giải tích (Normal Eq, QR, SVD) hoàn toàn nhất quán!")

    # 2. Kiểm tra Custom Gradient Descent hội tụ về nghiệm giải tích
    model_gd = CustomLinearRegression(learning_rate=0.1, max_iter=2000, tol=1e-8, fit_intercept=True)
    model_gd.fit(X, y)
    w_gd = model_gd.w_

    rel_error = np.linalg.norm(w_gd - w_svd) / np.linalg.norm(w_svd)
    logger.info(f"Độ lệch tương đối giữa Custom GD và SVD: {rel_error:.4e}")

    assert rel_error < 1e-3, f"Custom GD không hội tụ sát nghiệm giải tích: {rel_error}"
    logger.info(f"[PASS] Custom GD hội tụ xuất sắc về nghiệm giải tích (Relative Error = {rel_error:.4e} < 1e-3)!")
    print(f"[PASS] Closed-form Parity & GD Convergence PASSED! Rel Error: {rel_error:.4e}")
    return True

if __name__ == "__main__":
    test_closed_form_parity()
