import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from .regularization import CustomRidgeRegression, CustomLassoRegression, CustomElasticNet

def compute_ridge_path(X: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """
    Tính đường đi hệ số Ridge: W_path shape (n_alphas, M)
    """
    ridge = CustomRidgeRegression(alpha=1.0)
    ridge.fit(X, y)
    
    W_path = []
    for a in alphas:
        ridge._update_coef_from_cache(a)
        W_path.append(ridge.coef_.copy())
        
    return np.array(W_path)


def compute_lasso_path(
    X: np.ndarray,
    y: np.ndarray,
    alphas: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính đường đi hệ số LASSO với Warm-Start dọc theo dải alpha giảm dần.
    Trả về: (sorted_alphas, W_path)
    """
    sorted_alphas = np.sort(alphas)[::-1]
    W_path = []
    
    current_w = None
    for a in sorted_alphas:
        lasso = CustomLassoRegression(alpha=a, max_iter=max_iter, tol=tol)
        lasso.fit(X, y, init_w=current_w)
        current_w = lasso.coef_.copy()
        W_path.append(current_w)
        
    return sorted_alphas, np.array(W_path)


def extract_lasso_feature_selection(
    coef: np.ndarray,
    feature_names: List[str],
    threshold: float = 1e-6
) -> pd.DataFrame:
    """
    Trích xuất danh sách đặc trưng được giữ lại bởi LASSO (coef != 0).
    """
    selected_mask = np.abs(coef) > threshold
    selected_indices = np.where(selected_mask)[0]
    
    records = []
    for idx in selected_indices:
        records.append({
            "feature_index": int(idx),
            "feature_name": feature_names[idx],
            "coefficient": float(coef[idx]),
            "abs_coefficient": float(abs(coef[idx])),
            "is_nonlinear": bool("__x__" in feature_names[idx] or "sq__" in feature_names[idx] or "log1p__" in feature_names[idx])
        })
        
    df_selected = pd.DataFrame(records).sort_values(by="abs_coefficient", ascending=False).reset_index(drop=True)
    return df_selected


def compute_nonlinear_waterfall(
    coef: np.ndarray,
    intercept: float,
    X_mean: np.ndarray,
    y_mean: float,
    x_sample: np.ndarray,
    feature_names: List[str],
    top_k: int = 10
) -> pd.DataFrame:
    """
    Phân rã đóng góp Waterfall cho từng bài báo:
    hat{z}_i - y_mean = sum_m w_m * (phi_{i,m} - bar{phi}_m)
    """
    centered_phi = x_sample - X_mean
    contributions = coef * centered_phi
    
    records = []
    for j in range(len(coef)):
        records.append({
            "feature_name": feature_names[j],
            "contribution": float(contributions[j]),
            "abs_contribution": float(abs(contributions[j])),
            "is_nonlinear": bool("__x__" in feature_names[j] or "sq__" in feature_names[j] or "log1p__" in feature_names[j])
        })
        
    df_contrib = pd.DataFrame(records).sort_values(by="abs_contribution", ascending=False).reset_index(drop=True)
    return df_contrib.head(top_k)
