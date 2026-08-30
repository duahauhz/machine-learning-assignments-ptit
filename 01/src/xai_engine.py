import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional

def get_global_feature_importance(
    coef: np.ndarray,
    feature_names: List[str]
) -> pd.DataFrame:
    """
    Tính tầm quan trọng đặc trưng toàn cục (Global Feature Importance)
    dựa trên độ lớn tuyệt đối của hệ số hồi quy chuẩn hóa |beta_j|.
    """
    df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coef,
        'Abs_Coefficient': np.abs(coef),
        'Impact_Direction': ['Tích cực (+)' if c > 0 else 'Tiêu cực (-)' for c in coef]
    }).sort_values(by='Abs_Coefficient', ascending=False).reset_index(drop=True)

    return df


def explain_local_prediction(
    x_sample: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    mean_X: np.ndarray,
    feature_names: List[str],
    top_k: int = 10
) -> Dict:
    """
    Phân rã đóng góp cục bộ chính xác (Exact Linear Attribution) cho 1 bài báo cụ thể:
    y_hat_i - y_base = sum_j (w_j * (x_ij - mean_x_j))
    """
    # Baseline: Giá trị dự đoán khi các đặc trưng ở mức trung bình
    baseline = float(intercept + np.dot(mean_X, coef))
    
    # Đóng góp của từng đặc trưng
    contributions = coef * (x_sample - mean_X)
    predicted_val = float(intercept + np.dot(x_sample, coef))
    
    # Kiểm tra tính cộng tính: sum(contributions) + baseline == predicted_val
    total_delta = float(np.sum(contributions))
    
    contrib_df = pd.DataFrame({
        'Feature': feature_names,
        'Value': x_sample,
        'Mean_Value': mean_X,
        'Contribution': contributions,
        'Abs_Contribution': np.abs(contributions)
    }).sort_values(by='Abs_Contribution', ascending=False).reset_index(drop=True)

    top_pos = contrib_df[contrib_df['Contribution'] > 0].head(top_k)
    top_neg = contrib_df[contrib_df['Contribution'] < 0].head(top_k)

    return {
        'baseline': baseline,
        'predicted_val': predicted_val,
        'total_delta': total_delta,
        'all_contributions': contrib_df,
        'top_positive': top_pos,
        'top_negative': top_neg
    }
