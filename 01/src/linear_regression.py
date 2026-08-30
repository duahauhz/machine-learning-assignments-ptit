import time
import numpy as np
from typing import Optional, List, Dict
from src.math_engine import (
    add_intercept,
    compute_residuals,
    compute_mse_loss,
    compute_analytical_gradient
)

class CustomLinearRegression:
    """
    Thuật toán Hồi quy Tuyến tính cài đặt từ First Principles bằng NumPy.
    Hỗ trợ 3 chế độ tối ưu:
    1. Batch Gradient Descent (BGD)
    2. Mini-batch Gradient Descent (MBGD)
    3. Stochastic Gradient Descent (SGD) với Learning Rate Schedule
    """
    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-7,
        batch_size: Optional[int] = None,
        momentum: float = 0.0,
        lr_schedule: str = 'constant', # 'constant', 'decay', 'invscaling'
        decay_rate: float = 1e-4,
        clip_gradient: Optional[float] = 10.0,
        fit_intercept: bool = True,
        random_state: int = 42
    ):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.momentum = momentum
        self.lr_schedule = lr_schedule
        self.decay_rate = decay_rate
        self.clip_gradient = clip_gradient
        self.fit_intercept = fit_intercept
        self.random_state = random_state

        self.w_ = None              # Toàn bộ vector trọng số bao gồm cả bias nếu fit_intercept=True
        self.coef_ = None           # Trọng số của các đặc trưng w_1, ..., w_d
        self.intercept_ = None      # Hệ số chặn w_0 (bias)
        self.loss_history_: List[float] = []
        self.n_iter_: int = 0
        self.train_time_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomLinearRegression':
        """
        Huấn luyện mô hình bằng Gradient Descent.
        """
        start_time = time.time()
        rng = np.random.RandomState(self.random_state)
        
        # 1. Thêm cột Intercept nếu cần
        if self.fit_intercept:
            X_mat = add_intercept(X)
        else:
            X_mat = X.copy()

        N, d_ext = X_mat.shape
        y_vec = y.astype(np.float64)

        # 2. Khởi tạo trọng số và vận tốc momentum bằng vector 0
        w = np.zeros(d_ext, dtype=np.float64)
        v = np.zeros(d_ext, dtype=np.float64)
        self.loss_history_ = []

        initial_loss = compute_mse_loss(X_mat, w, y_vec)
        self.loss_history_.append(initial_loss)

        # 3. Xác định batch_size
        b_size = N if self.batch_size is None else min(max(1, self.batch_size), N)
        global_step = 0

        # 4. Vòng lặp tối ưu Gradient Descent
        for epoch in range(1, self.max_iter + 1):
            if b_size == N:
                # Batch Gradient Descent
                if self.lr_schedule == 'decay':
                    lr_t = self.learning_rate / (1.0 + self.decay_rate * epoch)
                elif self.lr_schedule == 'invscaling':
                    lr_t = self.learning_rate / np.sqrt(1.0 + self.decay_rate * epoch)
                else:
                    lr_t = self.learning_rate

                grad = compute_analytical_gradient(X_mat, w, y_vec)
                if self.clip_gradient is not None:
                    grad_norm = np.linalg.norm(grad)
                    if grad_norm > self.clip_gradient:
                        grad = grad * (self.clip_gradient / grad_norm)

                v = self.momentum * v + lr_t * grad
                w = w - v
            else:
                # Mini-batch hoặc SGD
                indices = rng.permutation(N)
                for start_idx in range(0, N, b_size):
                    global_step += 1
                    batch_idx = indices[start_idx : start_idx + b_size]
                    X_b = X_mat[batch_idx]
                    y_b = y_vec[batch_idx]

                    if self.lr_schedule == 'decay':
                        lr_t = self.learning_rate / (1.0 + self.decay_rate * global_step)
                    elif self.lr_schedule == 'invscaling':
                        lr_t = self.learning_rate / np.sqrt(1.0 + self.decay_rate * global_step)
                    else:
                        lr_t = self.learning_rate

                    grad_b = compute_analytical_gradient(X_b, w, y_b)
                    if self.clip_gradient is not None:
                        grad_norm = np.linalg.norm(grad_b)
                        if grad_norm > self.clip_gradient:
                            grad_b = grad_b * (self.clip_gradient / grad_norm)

                    v = self.momentum * v + lr_t * grad_b
                    w = w - v

            current_loss = compute_mse_loss(X_mat, w, y_vec)
            self.loss_history_.append(current_loss)

            # Kiểm tra phân kỳ (Bùng nổ gradient)
            if np.isnan(current_loss) or np.isinf(current_loss):
                self.n_iter_ = epoch
                break

            # Kiểm tra điều kiện dừng sớm (Early Stopping)
            prev_loss = self.loss_history_[-2]
            if abs(prev_loss - current_loss) < self.tol:
                self.n_iter_ = epoch
                break
        else:
            self.n_iter_ = self.max_iter

        self.train_time_ = time.time() - start_time
        self.w_ = w

        if self.fit_intercept:
            self.intercept_ = float(w[0])
            self.coef_ = w[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coef_ = w.copy()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Dự đoán đầu ra: y_hat = X * coef + intercept
        """
        if self.w_ is None:
            raise ValueError("Mô hình chưa được huấn luyện (fit)!")
        
        if self.fit_intercept:
            X_mat = add_intercept(X)
        else:
            X_mat = X
            
        return np.dot(X_mat, self.w_)
