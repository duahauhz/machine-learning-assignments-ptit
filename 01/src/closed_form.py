import time
import numpy as np
from typing import Tuple, Optional
from src.math_engine import add_intercept

def solve_normal_equation(X: np.ndarray, y: np.ndarray, fit_intercept: bool = True) -> np.ndarray:
    """
    Nghiệm giải tích phương trình chuẩn (Normal Equation):
    w* = (X^T X)^(-1) X^T y
    """
    X_mat = add_intercept(X) if fit_intercept else X
    XtX = np.dot(X_mat.T, X_mat)
    Xty = np.dot(X_mat.T, y)
    w_opt = np.linalg.solve(XtX, Xty)
    return w_opt


def solve_qr(X: np.ndarray, y: np.ndarray, fit_intercept: bool = True) -> np.ndarray:
    """
    Nghiệm giải tích sử dụng phân tích trực giao QR (QR Decomposition):
    X = Q * R  =>  R * w* = Q^T * y
    """
    X_mat = add_intercept(X) if fit_intercept else X
    Q, R = np.linalg.qr(X_mat)
    Qty = np.dot(Q.T, y)
    w_opt = np.linalg.solve(R, Qty)
    return w_opt


def solve_svd(X: np.ndarray, y: np.ndarray, fit_intercept: bool = True) -> np.ndarray:
    """
    Nghiệm giải tích sử dụng phân tích giá trị suy biến SVD (Moore-Penrose Pseudoinverse):
    X = U * Sigma * V^T  =>  w* = V * Sigma^+ * U^T * y = pinv(X) * y
    Phương pháp này ổn định số học cao nhất, không lo ma trận suy biến.
    """
    X_mat = add_intercept(X) if fit_intercept else X
    w_opt = np.linalg.pinv(X_mat).dot(y)
    return w_opt


class ClosedFormLinearRegression:
    """
    Mô hình Hồi quy Tuyến tính nghiệm giải tích độc lập để đối chứng.
    """
    def __init__(self, method: str = 'svd', fit_intercept: bool = True):
        if method not in ['normal_eq', 'qr', 'svd']:
            raise ValueError("Method phải là 'normal_eq', 'qr', hoặc 'svd'")
        self.method = method
        self.fit_intercept = fit_intercept
        self.w_ = None
        self.coef_ = None
        self.intercept_ = None
        self.train_time_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'ClosedFormLinearRegression':
        start_time = time.time()
        if self.method == 'normal_eq':
            self.w_ = solve_normal_equation(X, y, self.fit_intercept)
        elif self.method == 'qr':
            self.w_ = solve_qr(X, y, self.fit_intercept)
        elif self.method == 'svd':
            self.w_ = solve_svd(X, y, self.fit_intercept)

        self.train_time_ = time.time() - start_time

        if self.fit_intercept:
            self.intercept_ = float(self.w_[0])
            self.coef_ = self.w_[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coef_ = self.w_.copy()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise ValueError("Mô hình chưa được fit!")
        X_mat = add_intercept(X) if self.fit_intercept else X
        return np.dot(X_mat, self.w_)
