import numpy as np
from typing import Tuple

def add_intercept(X: np.ndarray) -> np.ndarray:
    """
    Thêm cột 1 vào ma trận đặc trưng cho hệ số tự do (Bias/Intercept):
    X_ext = [1, X]
    """
    N = X.shape[0]
    intercept = np.ones((N, 1), dtype=X.dtype)
    return np.hstack((intercept, X))


def compute_residuals(X: np.ndarray, w: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Tính vector phần dư: r(w) = y - Xw
    """
    return y - np.dot(X, w)


def compute_mse_loss(X: np.ndarray, w: np.ndarray, y: np.ndarray) -> float:
    """
    Hàm mất mát sai số toàn phương trung bình (Mean Squared Error):
    L(w) = (1/N) * ||y - Xw||_2^2
    """
    N = X.shape[0]
    r = compute_residuals(X, w, y)
    return float(np.dot(r, r) / N)


def compute_analytical_gradient(X: np.ndarray, w: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Đạo hàm giải tích (Gradient) của hàm mất mát theo tham số w:
    grad = (2/N) * X^T (Xw - y) = - (2/N) * X^T r
    """
    N = X.shape[0]
    r = compute_residuals(X, w, y)
    return (-2.0 / N) * np.dot(X.T, r)


def compute_numerical_gradient(
    X: np.ndarray,
    w: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-5
) -> np.ndarray:
    """
    Xấp xỉ Gradient bằng sai phân trung tâm hữu hạn (Finite Difference):
    grad_num[j] = (L(w + eps * e_j) - L(w - eps * e_j)) / (2 * eps)
    Dùng để kiểm thử độ chính xác của đạo hàm giải tích (Gradient Check).
    """
    grad_num = np.zeros_like(w, dtype=np.float64)
    w_copy = w.astype(np.float64, copy=True)

    for j in range(len(w)):
        w_copy[j] += eps
        loss_plus = compute_mse_loss(X, w_copy, y)
        w_copy[j] -= 2 * eps
        loss_minus = compute_mse_loss(X, w_copy, y)
        w_copy[j] += eps  # Phục hồi giá trị gốc

        grad_num[j] = (loss_plus - loss_minus) / (2.0 * eps)

    return grad_num


def compute_hessian(X: np.ndarray) -> np.ndarray:
    """
    Tính ma trận Hessian (đạo hàm bậc hai) của MSE Loss:
    H = (2/N) * X^T X
    """
    N = X.shape[0]
    return (2.0 / N) * np.dot(X.T, X)


def compute_lipschitz_constant(X: np.ndarray) -> Tuple[float, float]:
    """
    Tính hằng số Lipschitz L của gradient và tốc độ học tối đa để đảm bảo hội tụ:
    L = ||H||_2 = (2/N) * lambda_max(X^T X)
    eta_max = 2 / L
    """
    H = compute_hessian(X)
    eigenvalues = np.linalg.eigvalsh(H)
    lambda_max = float(np.max(eigenvalues))
    L = max(lambda_max, 1e-12)
    eta_max = 2.0 / L
    return L, eta_max


def compute_condition_number(X: np.ndarray) -> Tuple[float, float, float]:
    """
    Tính số điều kiện kappa của ma trận Hessian / ma trận gram X^T X:
    kappa = lambda_max / lambda_min
    """
    H = compute_hessian(X)
    eigenvalues = np.linalg.eigvalsh(H)
    lambda_min = float(np.min(eigenvalues))
    lambda_max = float(np.max(eigenvalues))
    
    if lambda_min <= 1e-12:
        kappa = float('inf')
    else:
        kappa = lambda_max / lambda_min
        
    return kappa, lambda_min, lambda_max


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Tính toán các chỉ số đánh giá hồi quy:
    R2 (Hệ số xác định), RMSE, MAE, Mean Relative Error
    """
    residuals = y_true - y_pred
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))
    
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    ss_res = float(np.sum(residuals ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }
