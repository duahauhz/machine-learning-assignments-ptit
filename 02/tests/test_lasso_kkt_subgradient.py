import numpy as np
from src.regularization import CustomLassoRegression
from src.math_engine import check_kkt_lasso
from src.logger import get_logger

def test_lasso_kkt_subgradient():
    """
    Kiểm thử điều kiện tối ưu KKT của nghiệm LASSO tìm được bởi Coordinate Descent.
    Tiêu chuẩn nghiệm thu: Max KKT violation < 10^-4 (PASS).
    """
    logger = get_logger("unit_tests", log_file="logs/unit_tests.log")
    logger.info("--> Chạy Test 3: test_lasso_kkt_subgradient...")

    np.random.seed(42)
    N, M = 300, 15
    X = np.random.randn(N, M)
    true_w = np.array([1.5, -2.0, 0.0, 0.0, 0.8, 0.0, -1.2, 0.0, 0.5, 0.0, 0.0, -0.3, 0.0, 0.0, 1.0])
    y = np.dot(X, true_w) + 0.2 * np.random.randn(N)

    lam = 0.1
    lasso = CustomLassoRegression(alpha=lam, max_iter=2000, tol=1e-7)
    lasso.fit(X, y)

    X_c = X - np.mean(X, axis=0)
    y_c = y - np.mean(y)

    is_valid, max_active_viol, max_zero_viol = check_kkt_lasso(X_c, y_c, lasso.coef_, lam, tol=1e-4)

    logger.info(f"Max vi phạm KKT trên tập active (w_j != 0): {max_active_viol:.2e}")
    logger.info(f"Max vi phạm KKT trên tập zero (w_j == 0): {max_zero_viol:.2e}")

    assert is_valid, f"Nghiệm LASSO không thỏa mãn điều kiện KKT: active={max_active_viol}, zero={max_zero_viol}"
    logger.info("PASS: test_lasso_kkt_subgradient hoàn toàn chính xác!")

if __name__ == "__main__":
    test_lasso_kkt_subgradient()
