import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from .regularization import CustomRidgeRegression, CustomLassoRegression, CustomElasticNet, CustomOLS
from .math_engine import compute_regression_metrics, r2_score, mean_squared_error

class CustomTimeSeriesSplit:
    """
    Chia dữ liệu theo dòng thời gian cuốn chiếu (Expanding Window / Rolling Time-Series Split).
    Đảm bảo: Train chỉ gồm dữ liệu quá khứ, Validation là dữ liệu tương lai gần.
    """
    def __init__(self, n_splits: int = 5):
        self.n_splits = n_splits

    def split(self, X: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        n_samples = len(X)
        fold_size = n_samples // (self.n_splits + 1)
        splits = []
        for i in range(1, self.n_splits + 1):
            train_end = fold_size * i
            val_end = fold_size * (i + 1) if i < self.n_splits else n_samples
            train_idx = np.arange(0, train_end)
            val_idx = np.arange(train_end, val_end)
            splits.append((train_idx, val_idx))
        return splits


def grid_search_ridge_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alphas: np.ndarray,
    n_splits: int = 5
) -> Tuple[float, pd.DataFrame]:
    """
    Grid search tìm lambda* tối ưu cho Ridge Regression bằng 5-Fold Time-Series CV.
    Tận dụng Eigendecomposition cache để quét hàng trăm lambda chỉ trong vài mili-giây!
    """
    ts_split = CustomTimeSeriesSplit(n_splits=n_splits)
    folds = ts_split.split(X_train)
    
    # Tiền tính toán Eigendecomposition cho từng fold
    fold_models = []
    for train_idx, val_idx in folds:
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        model = CustomRidgeRegression(alpha=1.0)
        model.fit(X_tr, y_tr)
        fold_models.append((model, val_idx))
        
    records = []
    best_alpha = alphas[0]
    best_cv_r2 = -float('inf')
    
    for alpha in alphas:
        val_r2_list = []
        val_rmse_list = []
        val_mae_list = []
        
        for model, val_idx in fold_models:
            model._update_coef_from_cache(alpha)
            X_val, y_val = X_train[val_idx], y_train[val_idx]
            preds = model.predict(X_val)
            
            val_r2_list.append(r2_score(y_val, preds))
            val_rmse_list.append(np.sqrt(mean_squared_error(y_val, preds)))
            val_mae_list.append(np.mean(np.abs(y_val - preds)))
            
        mean_r2 = float(np.mean(val_r2_list))
        mean_rmse = float(np.mean(val_rmse_list))
        mean_mae = float(np.mean(val_mae_list))
        
        records.append({
            "alpha": alpha,
            "CV_R2": mean_r2,
            "CV_RMSE": mean_rmse,
            "CV_MAE": mean_mae,
            "CV_R2_std": float(np.std(val_r2_list))
        })
        
        if mean_r2 > best_cv_r2:
            best_cv_r2 = mean_r2
            best_alpha = alpha
            
    df_results = pd.DataFrame(records)
    return best_alpha, df_results


def grid_search_lasso_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alphas: np.ndarray,
    n_splits: int = 5,
    max_iter: int = 500,
    tol: float = 1e-4
) -> Tuple[float, pd.DataFrame]:
    """
    Grid search tìm lambda* tối ưu cho LASSO bằng 5-Fold Time-Series CV với Warm-Start dọc theo lambda-path.
    """
    ts_split = CustomTimeSeriesSplit(n_splits=n_splits)
    folds = ts_split.split(X_train)
    
    # Sắp xếp alpha giảm dần để áp dụng Warm-Start
    sorted_alphas = np.sort(alphas)[::-1]
    
    records = []
    # Lưu trọng số w cho từng fold để làm Warm-Start
    fold_warm_w = [None for _ in range(n_splits)]
    
    alpha_metrics = {a: {"r2": [], "rmse": [], "mae": [], "sparsity": []} for a in sorted_alphas}
    
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]
        
        current_w = None
        for alpha in sorted_alphas:
            lasso = CustomLassoRegression(alpha=alpha, max_iter=max_iter, tol=tol)
            lasso.fit(X_tr, y_tr, init_w=current_w)
            current_w = lasso.coef_.copy()
            
            preds = lasso.predict(X_val)
            r2 = r2_score(y_val, preds)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            mae = np.mean(np.abs(y_val - preds))
            sparsity = np.mean(np.abs(lasso.coef_) <= 1e-8) * 100.0
            
            alpha_metrics[alpha]["r2"].append(r2)
            alpha_metrics[alpha]["rmse"].append(rmse)
            alpha_metrics[alpha]["mae"].append(mae)
            alpha_metrics[alpha]["sparsity"].append(sparsity)
            
    best_alpha = sorted_alphas[0]
    best_cv_r2 = -float('inf')
    
    for alpha in sorted_alphas:
        mean_r2 = float(np.mean(alpha_metrics[alpha]["r2"]))
        mean_rmse = float(np.mean(alpha_metrics[alpha]["rmse"]))
        mean_mae = float(np.mean(alpha_metrics[alpha]["mae"]))
        mean_sparsity = float(np.mean(alpha_metrics[alpha]["sparsity"]))
        
        records.append({
            "alpha": alpha,
            "CV_R2": mean_r2,
            "CV_RMSE": mean_rmse,
            "CV_MAE": mean_mae,
            "Sparsity_Percent": mean_sparsity
        })
        
        if mean_r2 > best_cv_r2:
            best_cv_r2 = mean_r2
            best_alpha = alpha
            
    df_results = pd.DataFrame(records).sort_values(by="alpha").reset_index(drop=True)
    return best_alpha, df_results
