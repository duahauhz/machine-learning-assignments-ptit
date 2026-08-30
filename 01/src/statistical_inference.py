import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Optional, Dict
from src.math_engine import add_intercept

def compute_parameter_statistics(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    feature_names: Optional[List[str]] = None,
    fit_intercept: bool = True
) -> pd.DataFrame:
    """
    Tính toán suy diễn thống kê cho các hệ số hồi quy:
    - Sai số chuẩn SE(w_j)
    - Giá trị thống kê t-stat
    - p-value (Kiểm định giả thuyết H_0: w_j = 0)
    - Khoảng tin cậy 95% [CI Lower, CI Upper]
    """
    X_mat = add_intercept(X) if fit_intercept else X
    N, p = X_mat.shape
    df = N - p  # Bậc tự do

    residuals = y - np.dot(X_mat, w)
    sse = np.dot(residuals, residuals)
    sigma2_hat = sse / df

    # Ma trận hiệp phương sai Cov(w) = sigma^2 * (X^T X)^(-1)
    XtX_inv = np.linalg.pinv(np.dot(X_mat.T, X_mat))
    cov_w = sigma2_hat * XtX_inv

    # Sai số chuẩn SE
    se = np.sqrt(np.maximum(np.diag(cov_w), 1e-15))

    # Thống kê t và p-value
    t_stats = w / se
    p_values = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=df))

    # Khoảng tin cậy 95% (alpha = 0.05)
    t_crit = stats.t.ppf(1.0 - 0.025, df=df)
    ci_lower = w - t_crit * se
    ci_upper = w + t_crit * se

    if feature_names is None:
        names = [f"x_{i}" for i in range(p)]
    else:
        names = (['Intercept'] + list(feature_names)) if fit_intercept else list(feature_names)

    summary_df = pd.DataFrame({
        'Feature': names,
        'Coefficient': w,
        'Std_Error': se,
        't_statistic': t_stats,
        'p_value': p_values,
        'CI_95_Lower': ci_lower,
        'CI_95_Upper': ci_upper,
        'Is_Significant': p_values < 0.05
    })

    return summary_df


def compute_vif(X: np.ndarray, feature_names: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Tính hệ số phóng đại phương sai (Variance Inflation Factor - VIF)
    để phát hiện đa cộng tuyến: VIF_j = 1 / (1 - R_j^2)
    """
    N, p = X.shape
    vif_values = []

    for j in range(p):
        y_j = X[:, j]
        X_other = np.delete(X, j, axis=1)
        X_other_ext = add_intercept(X_other)

        # Giải OLS bằng SVD
        w_j = np.linalg.pinv(X_other_ext).dot(y_j)
        y_pred = np.dot(X_other_ext, w_j)

        ss_tot = np.sum((y_j - np.mean(y_j)) ** 2)
        ss_res = np.sum((y_j - y_pred) ** 2)
        
        if ss_tot > 0:
            r2_j = max(0.0, min(1.0 - (ss_res / ss_tot), 0.999999))
            vif = 1.0 / (1.0 - r2_j)
        else:
            vif = 1.0

        vif_values.append(vif)

    names = feature_names if feature_names is not None else [f"x_{i}" for i in range(p)]

    vif_df = pd.DataFrame({
        'Feature': names,
        'VIF': vif_values,
        'Multicollinearity_Risk': ['High (VIF > 10)' if v > 10 else ('Moderate (VIF > 5)' if v > 5 else 'Low') for v in vif_values]
    }).sort_values(by='VIF', ascending=False).reset_index(drop=True)

    return vif_df
