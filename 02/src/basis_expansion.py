import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional

class CustomBasisExpansion:
    """
    Module mở rộng không gian cơ sở (Basis Expansion) 4 cấp độ phức tạp:
    - Level 0: Baseline tuyến tính nguyên bản (d = 55)
    - Level 1: Tương tác miền nghiệp vụ có định hướng (Domain Interactions, d ≈ 110)
    - Level 2: Đa thức bậc 2 chọn lọc (Filtered Quadratic, d ≈ 350)
    - Level 3: Đa thức bậc 2 toàn phần có lọc suy biến One-Hot (Full Poly Pruned, d ≈ 1,440)
    """
    def __init__(self, level: int = 0):
        self.level = level
        self.feature_names_in_: List[str] = []
        self.feature_names_out_: List[str] = []
        self.binary_cols_idx_: List[int] = []
        self.continuous_cols_idx_: List[int] = []
        self.kept_poly_indices_: Optional[List[int]] = None
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> 'CustomBasisExpansion':
        """
        Khảo sát cấu trúc ma trận huấn luyện, xác định các cột One-Hot và lập danh mục đặc trưng mở rộng.
        """
        N, d = X.shape
        if feature_names is not None:
            self.feature_names_in_ = list(feature_names)
        else:
            self.feature_names_in_ = [f"x{i}" for i in range(d)]

        # Phát hiện biến nhị phân One-Hot (chỉ nhận giá trị 0 hoặc 1)
        self.binary_cols_idx_ = []
        self.continuous_cols_idx_ = []
        for j in range(d):
            col_vals = np.unique(X[:, j])
            if len(col_vals) <= 2 and np.all(np.isin(col_vals, [0.0, 1.0])):
                self.binary_cols_idx_.append(j)
            else:
                self.continuous_cols_idx_.append(j)

        if self.level == 0:
            self.feature_names_out_ = list(self.feature_names_in_)

        elif self.level == 1:
            # Sinh tên cho Level 1
            names = list(self.feature_names_in_)
            # Thêm các tương tác nghiệp vụ
            # 1. Từ khóa x Ngày đăng & Kênh tin tức
            kw_cols = [c for c in self.feature_names_in_ if c.startswith('kw_avg')]
            day_cols = [c for c in self.feature_names_in_ if c.startswith('weekday_')]
            channel_cols = [c for c in self.feature_names_in_ if c.startswith('data_channel_')]
            
            for kw in kw_cols:
                for day in day_cols:
                    names.append(f"{kw}__x__{day}")
                for ch in channel_cols:
                    names.append(f"{kw}__x__{ch}")
            
            # 2. Nội dung x Cảm xúc
            content_cols = ['n_tokens_content', 'num_hrefs', 'num_imgs', 'num_videos', 'self_reference_avg_sharess']
            sentiment_cols = ['global_subjectivity', 'global_sentiment_polarity', 'rate_positive_words', 'rate_negative_words', 'title_sentiment_polarity']
            
            for c in content_cols:
                if c in self.feature_names_in_:
                    for s in sentiment_cols:
                        if s in self.feature_names_in_:
                            names.append(f"{c}__x__{s}")

            # 3. Tương tác đa phương tiện
            if 'num_imgs' in self.feature_names_in_ and 'num_videos' in self.feature_names_in_:
                names.append("num_imgs__x__num_videos")
            if 'num_hrefs' in self.feature_names_in_ and 'self_reference_avg_sharess' in self.feature_names_in_:
                names.append("num_hrefs__x__self_reference_avg_sharess")

            # 4. Phi tuyến đơn biến
            for c in ['n_tokens_content', 'num_hrefs', 'kw_avg_avg', 'title_subjectivity']:
                if c in self.feature_names_in_:
                    names.append(f"log1p__{c}")
                    names.append(f"sq__{c}")

            # Khử trùng lặp tên nếu có
            seen = set()
            self.feature_names_out_ = [x for x in names if not (x in seen or seen.add(x))]

        elif self.level == 2:
            # Đa thức bậc 2 chọn lọc: Bậc 1 + Bình phương biến liên tục + Tương tác nhóm quan trọng
            names = list(self.feature_names_in_)
            # Bình phương biến liên tục
            for j in self.continuous_cols_idx_:
                names.append(f"sq__{self.feature_names_in_[j]}")
            
            # Tương tác giữa các biến liên tục quan trọng
            key_continuous = [j for j in self.continuous_cols_idx_ if any(
                prefix in self.feature_names_in_[j] for prefix in ['kw_', 'n_tokens', 'num_', 'LDA_', 'global_', 'rate_']
            )]
            
            # Giới hạn số cặp tương tác chọn lọc để đạt ~350 features
            for i_idx, i in enumerate(key_continuous):
                for j in key_continuous[i_idx + 1:]:
                    # Chỉ lấy các cặp có ý nghĩa tương tác chéo
                    name_i = self.feature_names_in_[i]
                    name_j = self.feature_names_in_[j]
                    names.append(f"{name_i}__x__{name_j}")
                    if len(names) >= 350:
                        break
                if len(names) >= 350:
                    break
            self.feature_names_out_ = names

        elif self.level == 3:
            # Đa thức bậc 2 toàn phần có lọc cấu trúc suy biến One-Hot
            # 1. Bậc 1: d biến
            out_names = list(self.feature_names_in_)
            
            # 2. Bình phương: Chỉ lấy cho biến liên tục (loại bỏ x_i^2 = x_i cho biến binary)
            for j in self.continuous_cols_idx_:
                out_names.append(f"sq__{self.feature_names_in_[j]}")
                
            # 3. Tương tác chéo: x_i * x_j (i < j)
            # Lọc bỏ các cặp x_i * x_j = 0 (mutually exclusive one-hot)
            dummy_groups = [
                [j for j, c in enumerate(self.feature_names_in_) if c.startswith('weekday_')],
                [j for j, c in enumerate(self.feature_names_in_) if c.startswith('data_channel_')]
            ]
            
            for i in range(d):
                for j in range(i + 1, d):
                    # Kiểm tra xem i và j có thuộc cùng nhóm dummy loại trừ nhau không
                    is_mutually_exclusive = False
                    for group in dummy_groups:
                        if i in group and j in group:
                            is_mutually_exclusive = True
                            break
                    
                    if not is_mutually_exclusive:
                        name_i = self.feature_names_in_[i]
                        name_j = self.feature_names_in_[j]
                        out_names.append(f"{name_i}__x__{name_j}")
                        
            self.feature_names_out_ = out_names

        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Ánh xạ ma trận X sang không gian cơ sở mở rộng Phi(X).
        """
        if not self.is_fitted:
            raise ValueError("CustomBasisExpansion chưa được fit!")
            
        N, d = X.shape
        
        if self.level == 0:
            return X.copy()

        elif self.level == 1:
            cols = [X]
            # 1. Từ khóa x Ngày & Kênh
            kw_cols = [j for j, c in enumerate(self.feature_names_in_) if c.startswith('kw_avg')]
            day_cols = [j for j, c in enumerate(self.feature_names_in_) if c.startswith('weekday_')]
            channel_cols = [j for j, c in enumerate(self.feature_names_in_) if c.startswith('data_channel_')]
            
            for kw in kw_cols:
                for day in day_cols:
                    cols.append((X[:, kw] * X[:, day])[:, np.newaxis])
                for ch in channel_cols:
                    cols.append((X[:, kw] * X[:, ch])[:, np.newaxis])
                    
            # 2. Nội dung x Cảm xúc
            content_names = ['n_tokens_content', 'num_hrefs', 'num_imgs', 'num_videos', 'self_reference_avg_sharess']
            sentiment_names = ['global_subjectivity', 'global_sentiment_polarity', 'rate_positive_words', 'rate_negative_words', 'title_sentiment_polarity']
            content_cols = [j for j, c in enumerate(self.feature_names_in_) if c in content_names]
            sentiment_cols = [j for j, c in enumerate(self.feature_names_in_) if c in sentiment_names]
            
            for c in content_cols:
                for s in sentiment_cols:
                    cols.append((X[:, c] * X[:, s])[:, np.newaxis])
                    
            # 3. Đa phương tiện
            if 'num_imgs' in self.feature_names_in_ and 'num_videos' in self.feature_names_in_:
                i_imgs = self.feature_names_in_.index('num_imgs')
                i_vids = self.feature_names_in_.index('num_videos')
                cols.append((X[:, i_imgs] * X[:, i_vids])[:, np.newaxis])
                
            if 'num_hrefs' in self.feature_names_in_ and 'self_reference_avg_sharess' in self.feature_names_in_:
                i_href = self.feature_names_in_.index('num_hrefs')
                i_self = self.feature_names_in_.index('self_reference_avg_sharess')
                cols.append((X[:, i_href] * X[:, i_self])[:, np.newaxis])
                
            # 4. Phi tuyến đơn biến
            for c_name in ['n_tokens_content', 'num_hrefs', 'kw_avg_avg', 'title_subjectivity']:
                if c_name in self.feature_names_in_:
                    idx = self.feature_names_in_.index(c_name)
                    val = X[:, idx]
                    cols.append(np.log1p(np.abs(val))[:, np.newaxis])
                    cols.append((val ** 2)[:, np.newaxis])
                    
            res = np.hstack(cols)
            return res[:, :len(self.feature_names_out_)]

        elif self.level == 2:
            cols = [X]
            for j in self.continuous_cols_idx_:
                cols.append((X[:, j] ** 2)[:, np.newaxis])
                
            key_continuous = [j for j in self.continuous_cols_idx_ if any(
                prefix in self.feature_names_in_[j] for prefix in ['kw_', 'n_tokens', 'num_', 'LDA_', 'global_', 'rate_']
            )]
            
            for i_idx, i in enumerate(key_continuous):
                for j in key_continuous[i_idx + 1:]:
                    cols.append((X[:, i] * X[:, j])[:, np.newaxis])
                    if sum(c.shape[1] for c in cols) >= len(self.feature_names_out_):
                        break
                if sum(c.shape[1] for c in cols) >= len(self.feature_names_out_):
                    break
                    
            res = np.hstack(cols)
            return res[:, :len(self.feature_names_out_)]

        elif self.level == 3:
            cols = [X]
            for j in self.continuous_cols_idx_:
                cols.append((X[:, j] ** 2)[:, np.newaxis])
                
            dummy_groups = [
                [j for j, c in enumerate(self.feature_names_in_) if c.startswith('weekday_')],
                [j for j, c in enumerate(self.feature_names_in_) if c.startswith('data_channel_')]
            ]
            
            for i in range(d):
                for j in range(i + 1, d):
                    is_mutually_exclusive = False
                    for group in dummy_groups:
                        if i in group and j in group:
                            is_mutually_exclusive = True
                            break
                    if not is_mutually_exclusive:
                        cols.append((X[:, i] * X[:, j])[:, np.newaxis])
                        
            return np.hstack(cols)

    def fit_transform(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> np.ndarray:
        return self.fit(X, feature_names).transform(X)
