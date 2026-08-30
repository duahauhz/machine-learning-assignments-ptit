import numpy as np
from typing import Dict, Any, Tuple

def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MSE = (1/N) * sum((y_true - y_pred)^2)"""
    return float(np.mean((y_true - y_pred) ** 2))

def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE = sqrt(MSE)"""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAE = (1/N) * sum(|y_true - y_pred|)"""
    return float(np.mean(np.abs(y_true - y_pred)))

def median_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MedAE = median(|y_true - y_pred|)"""
    return float(np.median(np.abs(y_true - y_pred)))

def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE = (1/N) * sum(|y_true - y_pred| / (|y_true| + eps)) * 100%"""
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100.0)

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    R^2 = 1 - SS_res / SS_tot
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, is_log_scale: bool = True) -> Dict[str, float]:
    """
    Tính toán đầy đủ các chỉ số hồi quy trên cả thang đo hiện tại và thang đo gốc (nếu là log-scale).
    """
    metrics = {
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MedAE": median_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }
    
    if is_log_scale:
        # Chuyển về thang đo raw shares
        y_true_raw = np.expm1(y_true)
        y_pred_raw = np.maximum(0.0, np.expm1(y_pred)) # Shares không thể âm
        metrics["Raw_RMSE"] = root_mean_squared_error(y_true_raw, y_pred_raw)
        metrics["Raw_MAE"] = mean_absolute_error(y_true_raw, y_pred_raw)
        metrics["Raw_MedAE"] = median_absolute_error(y_true_raw, y_pred_raw)
        metrics["Raw_R2"] = r2_score(y_true_raw, y_pred_raw)
        
    return metrics

def condition_number(X: np.ndarray) -> float:
    """
    Tính số điều kiện kappa của ma trận X: kappa(X) = sigma_max / sigma_min
    """
    s = np.linalg.svd(X, compute_uv=False)
    sigma_max = s[0]
    sigma_min = s[-1]
    if sigma_min <= 1e-15:
        return float('inf')
    return float(sigma_max / sigma_min)

def check_kkt_lasso(
    Phi_c: np.ndarray,
    y_c: np.ndarray,
    w: np.ndarray,
    lam: float,
    tol: float = 1e-4
) -> Tuple[bool, float, float]:
    """
    Kiểm tra điều kiện KKT subgradient cho LASSO:
    Gradient của MSE: g = -(2/N) * Phi_c^T (y_c - Phi_c w)
    Điều kiện:
    - Nếu w_j > 0 => g_j + lam == 0
    - Nếu w_j < 0 => g_j - lam == 0
    - Nếu w_j == 0 => |g_j| <= lam
    
    Trả về: (is_valid, max_kkt_violation_active, max_kkt_violation_zero)
    """
    N = len(y_c)
    residual = y_c - np.dot(Phi_c, w)
    grad = -(2.0 / N) * np.dot(Phi_c.T, residual)
    
    active_idx = np.where(np.abs(w) > 1e-8)[0]
    zero_idx = np.where(np.abs(w) <= 1e-8)[0]
    
    max_active_viol = 0.0
    if len(active_idx) > 0:
        subgrad_active = grad[active_idx] + lam * np.sign(w[active_idx])
        max_active_viol = float(np.max(np.abs(subgrad_active)))
        
    max_zero_viol = 0.0
    if len(zero_idx) > 0:
        viol_zero = np.maximum(0.0, np.abs(grad[zero_idx]) - lam)
        max_zero_viol = float(np.max(viol_zero))
        
    max_viol = max(max_active_viol, max_zero_viol)
    is_valid = bool(max_viol < tol)
    
    return is_valid, max_active_viol, max_zero_viol
