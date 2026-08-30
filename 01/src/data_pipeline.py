import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional

class CustomStandardScaler:
    """
    Chuẩn hóa Z-score từ First Principles:
    x_scaled = (x - mean) / std
    """
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray) -> 'CustomStandardScaler':
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        # Tránh chia cho 0 nếu một đặc trưng có phương sai = 0
        self.std_[self.std_ == 0.0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise ValueError("Scaler chưa được fit trước khi transform!")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise ValueError("Scaler chưa được fit!")
        return X_scaled * self.std_ + self.mean_


class CustomMinMaxScaler:
    """
    Chuẩn hóa Min-Max Scaling về miền [0, 1]:
    x_scaled = (x - min) / (max - min)
    """
    def __init__(self):
        self.min_ = None
        self.max_ = None

    def fit(self, X: np.ndarray) -> 'CustomMinMaxScaler':
        self.min_ = np.min(X, axis=0)
        self.max_ = np.max(X, axis=0)
        diff = self.max_ - self.min_
        diff[diff == 0.0] = 1.0
        self._diff = diff
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.min_) / self._diff

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def load_and_clean_data(
    file_path: str,
    drop_dummy_col: bool = True
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Đọc dữ liệu, làm sạch tên cột, loại bỏ metadata phi đặc trưng và xử lý bẫy đa cộng tuyến.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại {file_path}")

    df = pd.read_csv(file_path)
    # 1. Chuẩn hóa tên cột: bỏ khoảng trắng thừa
    df.columns = [c.strip() for c in df.columns]

    # 2. Tách biến mục tiêu
    target_col = 'shares'
    if target_col not in df.columns:
        raise KeyError(f"Không tìm thấy cột mục tiêu '{target_col}' trong dataset!")
    
    y = df[target_col].copy()

    # 3. Loại bỏ metadata: url (URL bài báo) và timedelta (thời gian thu thập)
    drop_cols = ['url', 'timedelta', target_col]
    
    # 4. Tránh bẫy đa cộng tuyến hoàn hảo (Exact Linear Dependency Traps):
    # - Ngày trong tuần: sum(weekday_i) = 1 và is_weekend = sat + sun
    #   => Drop weekday_is_sunday và is_weekend (giữ lại 6 biến giả độc lập Monday->Saturday với Sunday làm mốc đối chứng)
    # - Chủ đề LDA: sum(LDA_k) = 1 (Simplex constraint) => Drop LDA_04
    if drop_dummy_col:
        if 'weekday_is_sunday' in df.columns:
            drop_cols.append('weekday_is_sunday')
        if 'is_weekend' in df.columns:
            drop_cols.append('is_weekend')
        if 'LDA_04' in df.columns:
            drop_cols.append('LDA_04')

    feature_cols = [c for c in df.columns if c not in drop_cols]
    X_df = df[feature_cols].copy()

    return X_df, y, feature_cols


def chronological_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Phân chia dữ liệu theo thứ tự xuất bản thời gian (Chronological Split).
    TUYỆT ĐỐI KHÔNG SHUFFLE để tránh rò rỉ dữ liệu (Temporal Leakage).
    """
    n_samples = len(X)
    split_idx = int(n_samples * train_ratio)

    X_train = X[:split_idx]
    y_train = y[:split_idx]
    X_test = X[split_idx:]
    y_test = y[split_idx:]

    return X_train, X_test, y_train, y_test


def apply_target_transform(y: np.ndarray) -> np.ndarray:
    """
    Biến đổi Log-transform z = ln(1 + y) nhằm ổn định phương sai và giảm độ lệch phải.
    """
    return np.log1p(y)


def inverse_target_transform(z: np.ndarray) -> np.ndarray:
    """
    Biến đổi ngược y = exp(z) - 1 về thang đo lượt chia sẻ thực tế.
    """
    return np.expm1(z)
