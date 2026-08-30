import numpy as np
from typing import Optional, Dict, Tuple, List

def soft_threshold(z: float, gamma: float) -> float:
    """
    Toán tử Soft-Thresholding: S_gamma(z) = sign(z) * max(|z| - gamma, 0)
    """
    if z > gamma:
        return z - gamma
    elif z < -gamma:
        return z + gamma
    else:
        return 0.0

def soft_threshold_vector(z: np.ndarray, gamma: float) -> np.ndarray:
    """
    Toán tử Soft-Thresholding trên vector/ma trận
    """
    return np.sign(z) * np.maximum(0.0, np.abs(z) - gamma)


class CustomOLS:
    """
    Hồi quy Tuyến tính OLS chuẩn mực với quy ước Centering:
    w_{1:M} = (Phi_c^T Phi_c)^(-1) Phi_c^T y_c
    w_0 = y_mean - x_mean^T w_{1:M}
    """
    def __init__(self):
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.X_mean_: Optional[np.ndarray] = None
        self.y_mean_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomOLS':
        N, M = X.shape
        self.X_mean_ = np.mean(X, axis=0)
        self.y_mean_ = float(np.mean(y))
        
        Phi_c = X - self.X_mean_
        y_c = y - self.y_mean_
        
        # Giải hệ phương trình chuẩn Phi_c^T Phi_c w = Phi_c^T y_c
        PhiT_Phi = np.dot(Phi_c.T, Phi_c)
        PhiT_y = np.dot(Phi_c.T, y_c)
        
        # Dùng lstsq để đảm bảo ổn định số học nếu có suy biến
        self.coef_, _, _, _ = np.linalg.lstsq(PhiT_Phi, PhiT_y, rcond=1e-10)
        self.intercept_ = float(self.y_mean_ - np.dot(self.X_mean_, self.coef_))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("Mô hình chưa được fit!")
        return np.dot(X, self.coef_) + self.intercept_


class CustomRidgeRegression:
    """
    Hồi quy Ridge (L2 Regularization) với Centering & Eigendecomposition Solver siêu tốc:
    L(w) = (1/N) ||y_c - Phi_c w||_2^2 + lambda ||w||_2^2
    """
    def __init__(self, alpha: float = 1.0):
        self.alpha: float = alpha  # Tương ứng lambda trong công thức toán
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.X_mean_: Optional[np.ndarray] = None
        self.y_mean_: float = 0.0
        
        # Cache Eigendecomposition để quét grid search siêu nhanh
        self.U_: Optional[np.ndarray] = None
        self.S_: Optional[np.ndarray] = None
        self.UT_PhiT_y_: Optional[np.ndarray] = None
        self.N_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomRidgeRegression':
        N, M = X.shape
        self.N_ = N
        self.X_mean_ = np.mean(X, axis=0)
        self.y_mean_ = float(np.mean(y))
        
        Phi_c = X - self.X_mean_
        y_c = y - self.y_mean_
        
        PhiT_Phi = np.dot(Phi_c.T, Phi_c)
        PhiT_y = np.dot(Phi_c.T, y_c)
        
        # Phân tích phổ Hermite/Symmetric: PhiT_Phi = U S U^T
        self.S_, self.U_ = np.linalg.eigh(PhiT_Phi)
        self.UT_PhiT_y_ = np.dot(self.U_.T, PhiT_y)
        
        # Tính nghiệm với alpha hiện tại: w = U (S + N * lambda * I)^(-1) U^T PhiT_y
        self._update_coef_from_cache(self.alpha)
        return self

    def _update_coef_from_cache(self, lam: float):
        """Cập nhật nhanh nghiệm với một giá trị lambda bất kỳ từ cache Eigendecomposition"""
        diag_inv = 1.0 / (self.S_ + self.N_ * lam)
        self.coef_ = np.dot(self.U_, diag_inv * self.UT_PhiT_y_)
        self.intercept_ = float(self.y_mean_ - np.dot(self.X_mean_, self.coef_))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("Mô hình chưa được fit!")
        return np.dot(X, self.coef_) + self.intercept_


try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False


class CustomLassoRegression:
    """
    Hồi quy LASSO (L1 Regularization) với Centering:
    L(w) = (1/N) ||y_c - Phi_c w||_2^2 + lambda ||w||_1
    Hỗ trợ cả GPU FISTA (PyTorch CUDA) cho ma trận lớn và CPU Cyclic Coordinate Descent.
    """
    def __init__(self, alpha: float = 0.01, max_iter: int = 1000, tol: float = 1e-4, use_gpu: bool = True):
        self.alpha: float = alpha  # Tương ứng lambda trong công thức toán
        self.max_iter: int = max_iter
        self.tol: float = tol
        self.use_gpu: bool = use_gpu and HAS_CUDA
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.X_mean_: Optional[np.ndarray] = None
        self.y_mean_: float = 0.0
        self.n_iter_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, init_w: Optional[np.ndarray] = None) -> 'CustomLassoRegression':
        N, M = X.shape
        self.X_mean_ = np.mean(X, axis=0)
        self.y_mean_ = float(np.mean(y))
        
        Phi_c = X - self.X_mean_
        y_c = y - self.y_mean_

        # Tăng tốc GPU FISTA khi có CUDA và ma trận đủ lớn
        if self.use_gpu and (N * M >= 5000):
            device = 'cuda'
            Phi_t = torch.as_tensor(Phi_c, dtype=torch.float32, device=device)
            y_t = torch.as_tensor(y_c, dtype=torch.float32, device=device)

            # Ước lượng hằng số Lipschitz qua Power Iteration
            v = torch.randn(M, device=device)
            v = v / torch.norm(v)
            for _ in range(10):
                v = torch.matmul(Phi_t.T, torch.matmul(Phi_t, v))
                v = v / (torch.norm(v) + 1e-12)
            L_lip = (2.0 / N) * float(torch.norm(torch.matmul(Phi_t, v)) ** 2)
            lr = 1.0 / (L_lip + 1e-8)
            gamma = lr * self.alpha

            if init_w is not None and len(init_w) == M:
                w = torch.as_tensor(init_w, dtype=torch.float32, device=device)
            else:
                w = torch.zeros(M, dtype=torch.float32, device=device)

            z = w.clone()
            t = 1.0

            for it in range(self.max_iter):
                w_old = w.clone()
                r = torch.matmul(Phi_t, z) - y_t
                grad = (2.0 / N) * torch.matmul(Phi_t.T, r)
                
                u = z - lr * grad
                w = torch.sign(u) * torch.clamp(torch.abs(u) - gamma, min=0.0)

                diff = float(torch.max(torch.abs(w - w_old)).item())
                if diff < self.tol:
                    self.n_iter_ = it + 1
                    break

                t_next = (1.0 + np.sqrt(1.0 + 4.0 * t ** 2)) / 2.0
                z = w + ((t - 1.0) / t_next) * (w - w_old)
                t = t_next
            else:
                self.n_iter_ = self.max_iter

            self.coef_ = w.cpu().numpy().astype(np.float64)
        else:
            # Fallback: CPU Cyclic Coordinate Descent
            z_diag = np.sum(Phi_c ** 2, axis=0)
            z_diag = np.where(z_diag == 0.0, 1.0, z_diag)
            
            if init_w is not None and len(init_w) == M:
                w = init_w.astype(np.float64).copy()
            else:
                w = np.zeros(M, dtype=np.float64)
                
            r = y_c - np.dot(Phi_c, w)
            threshold_gamma = (N * self.alpha) / 2.0
            
            for iteration in range(self.max_iter):
                max_change = 0.0
                for j in range(M):
                    w_old = w[j]
                    rho_j = np.dot(Phi_c[:, j], r) + w_old * z_diag[j]
                    w_new = soft_threshold(rho_j, threshold_gamma) / z_diag[j]
                    
                    if w_new != w_old:
                        diff = w_new - w_old
                        w[j] = w_new
                        r -= diff * Phi_c[:, j]
                        change = abs(diff)
                        if change > max_change:
                            max_change = change
                            
                if max_change < self.tol:
                    self.n_iter_ = iteration + 1
                    break
            else:
                self.n_iter_ = self.max_iter
                
            self.coef_ = w
            
        self.intercept_ = float(self.y_mean_ - np.dot(self.X_mean_, self.coef_))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("Mô hình chưa được fit!")
        return np.dot(X, self.coef_) + self.intercept_


class CustomElasticNet:
    """
    Hồi quy Elastic Net (L1 + L2 Regularization) với Centering:
    L(w) = (1/N) ||y_c - Phi_c w||_2^2 + lambda * l1_ratio * ||w||_1 + [lambda * (1 - l1_ratio) / 2] * ||w||_2^2
    Hỗ trợ cả GPU FISTA (PyTorch CUDA) và CPU Coordinate Descent.
    """
    def __init__(self, alpha: float = 0.01, l1_ratio: float = 0.5, max_iter: int = 1000, tol: float = 1e-4, use_gpu: bool = True):
        self.alpha: float = alpha
        self.l1_ratio: float = l1_ratio
        self.max_iter: int = max_iter
        self.tol: float = tol
        self.use_gpu: bool = use_gpu and HAS_CUDA
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.X_mean_: Optional[np.ndarray] = None
        self.y_mean_: float = 0.0
        self.n_iter_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, init_w: Optional[np.ndarray] = None) -> 'CustomElasticNet':
        N, M = X.shape
        self.X_mean_ = np.mean(X, axis=0)
        self.y_mean_ = float(np.mean(y))
        
        Phi_c = X - self.X_mean_
        y_c = y - self.y_mean_
        
        # Tăng tốc GPU FISTA
        if self.use_gpu and (N * M >= 5000):
            device = 'cuda'
            Phi_t = torch.as_tensor(Phi_c, dtype=torch.float32, device=device)
            y_t = torch.as_tensor(y_c, dtype=torch.float32, device=device)

            v = torch.randn(M, device=device)
            v = v / torch.norm(v)
            for _ in range(10):
                v = torch.matmul(Phi_t.T, torch.matmul(Phi_t, v))
                v = v / (torch.norm(v) + 1e-12)
            L_smooth = (2.0 / N) * float(torch.norm(torch.matmul(Phi_t, v)) ** 2) + self.alpha * (1.0 - self.l1_ratio)
            lr = 1.0 / (L_smooth + 1e-8)
            gamma = lr * (self.alpha * self.l1_ratio)

            if init_w is not None and len(init_w) == M:
                w = torch.as_tensor(init_w, dtype=torch.float32, device=device)
            else:
                w = torch.zeros(M, dtype=torch.float32, device=device)

            z = w.clone()
            t = 1.0

            for it in range(self.max_iter):
                w_old = w.clone()
                r = torch.matmul(Phi_t, z) - y_t
                grad = (2.0 / N) * torch.matmul(Phi_t.T, r) + (self.alpha * (1.0 - self.l1_ratio)) * z
                u = z - lr * grad
                w = torch.sign(u) * torch.clamp(torch.abs(u) - gamma, min=0.0)

                diff = float(torch.max(torch.abs(w - w_old)).item())
                if diff < self.tol:
                    self.n_iter_ = it + 1
                    break

                t_next = (1.0 + np.sqrt(1.0 + 4.0 * t ** 2)) / 2.0
                z = w + ((t - 1.0) / t_next) * (w - w_old)
                t = t_next
            else:
                self.n_iter_ = self.max_iter

            self.coef_ = w.cpu().numpy().astype(np.float64)
        else:
            # CPU Coordinate Descent
            z_diag = np.sum(Phi_c ** 2, axis=0)
            z_diag = np.where(z_diag == 0.0, 1.0, z_diag)
            
            if init_w is not None and len(init_w) == M:
                w = init_w.astype(np.float64).copy()
            else:
                w = np.zeros(M, dtype=np.float64)
                
            r = y_c - np.dot(Phi_c, w)
            threshold_gamma = (N * self.alpha * self.l1_ratio) / 2.0
            l2_denom_term = (N * self.alpha * (1.0 - self.l1_ratio)) / 2.0
            
            for iteration in range(self.max_iter):
                max_change = 0.0
                for j in range(M):
                    w_old = w[j]
                    rho_j = np.dot(Phi_c[:, j], r) + w_old * z_diag[j]
                    w_new = soft_threshold(rho_j, threshold_gamma) / (z_diag[j] + l2_denom_term)
                    
                    if w_new != w_old:
                        diff = w_new - w_old
                        w[j] = w_new
                        r -= diff * Phi_c[:, j]
                        change = abs(diff)
                        if change > max_change:
                            max_change = change
                            
                if max_change < self.tol:
                    self.n_iter_ = iteration + 1
                    break
            else:
                self.n_iter_ = self.max_iter
                
            self.coef_ = w
            
        self.intercept_ = float(self.y_mean_ - np.dot(self.X_mean_, self.coef_))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("Mô hình chưa được fit!")
        return np.dot(X, self.coef_) + self.intercept_
