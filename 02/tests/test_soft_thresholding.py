import numpy as np
from src.regularization import soft_threshold, CustomLassoRegression
from src.logger import get_logger

def test_soft_thresholding():
    """
    Kiểm thử toán tử Soft-Thresholding và nghiệm LASSO trên dữ liệu trực giao.
    Tiêu chuẩn nghiệm thu: Sai số tuyệt đối < 10^-10 (PASS).
    """
    logger = get_logger("unit_tests", log_file="logs/unit_tests.log")
    logger.info("--> Chạy Test 1: test_soft_thresholding...")

    # 1. Kiểm tra từng trường hợp điểm biên toán tử Soft-Thresholding
    gamma = 0.5
    assert abs(soft_threshold(1.2, gamma) - 0.7) < 1e-12, "Lỗi soft_threshold với z > gamma"
    assert abs(soft_threshold(-1.2, gamma) - (-0.7)) < 1e-12, "Lỗi soft_threshold với z < -gamma"
    assert abs(soft_threshold(0.3, gamma) - 0.0) < 1e-12, "Lỗi soft_threshold với |z| <= gamma"
    assert abs(soft_threshold(-0.3, gamma) - 0.0) < 1e-12, "Lỗi soft_threshold với |z| <= gamma"

    # 2. Kiểm tra nghiệm giải tích trên ma trận trực giao đã center (Orthogonal Design)
    # Để X_c^T X_c = N * I thì X phải có mean = 0 trước khi trực giao hóa
    np.random.seed(42)
    N, M = 300, 10
    raw_mat = np.random.randn(N, M)
    # Center trước
    raw_mat = raw_mat - np.mean(raw_mat, axis=0)
    # QR phân rã để lấy Q trực giao (Q^T Q = I và sum_i Q_{i,j} = 0)
    Q, _ = np.linalg.qr(raw_mat)
    # Đảm bảo Q trực giao và có mean = 0
    X_ortho = Q * np.sqrt(N)
    
    true_w = np.array([2.5, -1.8, 0.0, 0.0, 0.9, -0.4, 0.0, 1.2, 0.0, -0.7])
    y = np.dot(X_ortho, true_w) + 0.05 * np.random.randn(N)
    
    # Chuẩn hóa tâm y
    y_mean = np.mean(y)
    y_c = y - y_mean
    X_c = X_ortho - np.mean(X_ortho, axis=0) # Đã là 0
    
    lam = 0.2
    # Nghiệm giải tích LASSO trên ma trận trực giao centered:
    # w_j^* = S_{ (N * lam) / (2 * z_j) } ( rho_j / z_j )
    z_diag = np.sum(X_c ** 2, axis=0)
    rho = np.dot(X_c.T, y_c)
    analytic_w = np.array([soft_threshold(rho[j], (N * lam) / 2.0) / z_diag[j] for j in range(M)])
    
    # Chạy Coordinate Descent CustomLassoRegression
    lasso = CustomLassoRegression(alpha=lam, max_iter=2000, tol=1e-12)
    lasso.fit(X_ortho, y)
    
    max_diff = np.max(np.abs(lasso.coef_ - analytic_w))
    logger.info(f"Độ lệch tối đa giữa Coordinate Descent và nghiệm giải tích trực giao: {max_diff:.2e}")
    
    assert max_diff < 1e-10, f"Độ lệch LASSO trực giao vượt ngưỡng: {max_diff}"
    logger.info("PASS: test_soft_thresholding hoàn toàn chính xác!")

if __name__ == "__main__":
    test_soft_thresholding()
