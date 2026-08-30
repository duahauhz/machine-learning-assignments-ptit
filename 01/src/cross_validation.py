import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.model_selection import TimeSeriesSplit, KFold
from src.math_engine import add_intercept, compute_hessian, compute_regression_metrics
from src.data_pipeline import inverse_target_transform

class MeanPredictor:
    """
    Baseline dự đoán trung bình (Dummy / Naive Mean Predictor).
    Dự đoán giá trị kỳ vọng trung bình: y_hat = mean(y_train).
    """
    def __init__(self):
        self.mean_val_ = 0.0
        self.train_time_ = 0.0001
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.mean_val_ = float(np.mean(y))
        return self
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.mean_val_, dtype=np.float64)


class MedianPredictor:
    """
    Baseline dự đoán trung vị (Dummy / Naive Median Predictor).
    Dự đoán giá trị trung vị: y_hat = median(y_train).
    """
    def __init__(self):
        self.median_val_ = 0.0
        self.train_time_ = 0.0001
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.median_val_ = float(np.median(y))
        return self
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.median_val_, dtype=np.float64)


def perform_cross_validation(
    models: List[Tuple[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
    method: str = 'timeseries'
) -> pd.DataFrame:
    """
    Thực hiện Cross Validation trên tập Huấn luyện (Train Set) để so sánh và lựa chọn mô hình:
    - method='timeseries': Phân chia mở rộng theo chuỗi thời gian (Expanding Window TimeSeriesSplit).
    - method='kfold': Phân chia 5-Fold KFold ngẫu nhiên.
    """
    if method == 'timeseries':
        cv = TimeSeriesSplit(n_splits=n_splits)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        
    splits = list(cv.split(X_train))
    results = []
    
    for name, model_spec in models:
        r2_scores = []
        rmse_scores = []
        mae_log_scores = []
        mae_raw_scores = []
        train_times = []
        
        for fold, (t_idx, v_idx) in enumerate(splits):
            X_tr, y_tr = X_train[t_idx], y_train[t_idx]
            X_val, y_val = X_train[v_idx], y_train[v_idx]
            
            # Tạo model instance
            if callable(model_spec):
                model = model_spec(X_tr, y_tr)
            else:
                import copy
                model = copy.deepcopy(model_spec)
                
            model.fit(X_tr, y_tr)
            
            t_time = getattr(model, 'train_time_', 0.01)
            train_times.append(t_time)
            
            z_pred = model.predict(X_val)
            metrics = compute_regression_metrics(y_val, z_pred)
            
            y_val_raw = inverse_target_transform(y_val)
            z_pred_clipped = np.clip(z_pred, 0.0, 15.0)
            y_pred_raw = inverse_target_transform(z_pred_clipped)
            mae_raw = float(np.mean(np.abs(y_val_raw - y_pred_raw)))
            
            r2_scores.append(metrics['r2'])
            rmse_scores.append(metrics['rmse'])
            mae_log_scores.append(metrics['mae'])
            mae_raw_scores.append(mae_raw)
            
        results.append({
            'Model': name,
            'CV_R2_Mean': round(float(np.mean(r2_scores)), 4),
            'CV_R2_Std': round(float(np.std(r2_scores)), 4),
            'CV_RMSE_Mean': round(float(np.mean(rmse_scores)), 4),
            'CV_RMSE_Std': round(float(np.std(rmse_scores)), 4),
            'CV_MAE_Log_Mean': round(float(np.mean(mae_log_scores)), 4),
            'CV_MAE_Log_Std': round(float(np.std(mae_log_scores)), 4),
            'CV_MAE_Raw_Mean': round(float(np.mean(mae_raw_scores)), 2),
            'CV_MAE_Raw_Std': round(float(np.std(mae_raw_scores)), 2),
            'Avg_Train_Time_s': round(float(np.mean(train_times)), 4)
        })
        
    return pd.DataFrame(results)
