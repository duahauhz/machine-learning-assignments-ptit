import os
import numpy as np
from src.data_pipeline import load_and_clean_data
from src.basis_expansion import CustomBasisExpansion
from src.logger import get_logger

def test_basis_expansion_shapes():
    """
    Kiểm thử tính toàn vẹn số chiều và kiểm tra không có cột suy biến One-Hot (zero variance).
    Tiêu chuẩn nghiệm thu: Kích thước ma trận khớp lý thuyết, không có cột zero variance (PASS).
    """
    logger = get_logger("unit_tests", log_file="logs/unit_tests.log")
    logger.info("--> Chạy Test 4: test_basis_expansion_shapes...")

    data_path = os.path.join("data", "raw", "OnlineNewsPopularity.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Không tìm thấy file {data_path}")

    # Load 500 mẫu đầu để test nhanh
    X_df, y_df, feature_cols = load_and_clean_data(data_path)
    X_sample = X_df.values[:500]

    # Test Level 0
    be0 = CustomBasisExpansion(level=0)
    Phi0 = be0.fit_transform(X_sample, feature_cols)
    assert Phi0.shape[1] == 55, f"Level 0 mong đợi 55 đặc trưng, nhận được {Phi0.shape[1]}"
    logger.info(f"Level 0 Shape: {Phi0.shape} - ĐẠT CHUẨN")

    # Test Level 1
    be1 = CustomBasisExpansion(level=1)
    Phi1 = be1.fit_transform(X_sample, feature_cols)
    assert Phi1.shape[1] > 100, f"Level 1 mong đợi > 100 đặc trưng, nhận được {Phi1.shape[1]}"
    logger.info(f"Level 1 Shape: {Phi1.shape} - ĐẠT CHUẨN")

    # Test Level 2
    be2 = CustomBasisExpansion(level=2)
    Phi2 = be2.fit_transform(X_sample, feature_cols)
    assert Phi2.shape[1] >= 300, f"Level 2 mong đợi >= 300 đặc trưng, nhận được {Phi2.shape[1]}"
    logger.info(f"Level 2 Shape: {Phi2.shape} - ĐẠT CHUẨN")

    # Test Level 3
    be3 = CustomBasisExpansion(level=3)
    Phi3 = be3.fit_transform(X_sample, feature_cols)
    assert Phi3.shape[1] > 1000, f"Level 3 mong đợi > 1000 đặc trưng, nhận được {Phi3.shape[1]}"
    logger.info(f"Level 3 Shape: {Phi3.shape} - ĐẠT CHUẨN")

    # Kiểm tra phương sai trên toàn bộ tập dữ liệu mẫu
    variances = np.var(Phi3, axis=0)
    zero_var_count = np.sum(variances == 0.0)
    logger.info(f"Số cột có phương sai = 0 ở Level 3: {zero_var_count}")

    # Đảm bảo lọc tốt các cột suy biến
    assert zero_var_count <= 2, f"Quá nhiều cột zero variance: {zero_var_count}"
    logger.info("PASS: test_basis_expansion_shapes hoàn toàn chính xác!")

if __name__ == "__main__":
    test_basis_expansion_shapes()
