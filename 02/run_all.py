import os
import sys
import time

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Thêm thư mục hiện tại vào PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.logger import get_logger
from tests.test_soft_thresholding import test_soft_thresholding
from tests.test_ridge_parity import test_ridge_parity
from tests.test_lasso_kkt_subgradient import test_lasso_kkt_subgradient
from tests.test_basis_expansion_shapes import test_basis_expansion_shapes
from experiments.exp1_basis_complexity_overfitting import run_experiment_1
from experiments.exp2_regularization_paths import run_experiment_2
from experiments.exp3_model_selection_benchmark import run_experiment_3
from experiments.exp4_xai_and_diagnostics import run_experiment_4

def main():
    logger = get_logger("pipeline_execution", log_file="logs/pipeline_execution.log")
    start_total_time = time.time()

    logger.info("================================================================================")
    logger.info("KHỞI CHẠY TOÀN BỘ PIPELINE THỰC NGHIỆM VÀ KIỂM THỬ BÀI 2 (ONLINE NEWS)")
    logger.info("BASIS EXPANSION, REGULARIZATION, AND ADVANCED RESIDUAL DIAGNOSTICS")
    logger.info("================================================================================")

    # ---------------------------------------------------------
    # 1. GIAI ĐOẠN 1: UNIT TESTS TOÁN HỌC & TÍNH ĐÚNG ĐẮN (100% PASS)
    # ---------------------------------------------------------
    print("\n[PHẦN 1/2] Đang chạy bộ kiểm thử toán học định lượng (Unit Tests)...")
    logger.info("[PHẦN 1/2] Đang chạy bộ kiểm thử toán học định lượng (Unit Tests)...")

    try:
        test_soft_thresholding()
        test_ridge_parity()
        test_lasso_kkt_subgradient()
        test_basis_expansion_shapes()
        print("--> TẤT CẢ UNIT TESTS TOÁN HỌC ĐÃ ĐẠT CHUẨN XUẤT SẮC (PASS 100%)!\n")
        logger.info("TẤT CẢ UNIT TESTS TOÁN HỌC ĐÃ ĐẠT CHUẨN XUẤT SẮC (PASS 100%)!")
    except Exception as e:
        logger.error(f"Lỗi kiểm thử toán học: {e}", exc_info=True)
        print(f"XẢY RA LỖI TRONG QUÁ TRÌNH KIỂM THỬ: {e}")
        sys.exit(1)

    # ---------------------------------------------------------
    # 2. GIAI ĐOẠN 2: CHẠY 4 KỊCH BẢN THỰC NGHIỆM KHOA HỌC
    # ---------------------------------------------------------
    print("[PHẦN 2/2] Đang chạy các kịch bản thực nghiệm khoa học...")
    logger.info("[PHẦN 2/2] Đang chạy các kịch bản thực nghiệm khoa học...")

    print(" -> Chạy Thực nghiệm 1: Khảo sát 4 cấp độ cơ sở & Overfitting trên OLS...")
    run_experiment_1()

    print(" -> Chạy Thực nghiệm 2: Đường đi điều chuẩn (Regularization Paths) của Ridge/LASSO/ElasticNet...")
    run_experiment_2()

    print(" -> Chạy Thực nghiệm 3: 5-Fold Time-Series CV chọn siêu tham số & Đối chứng công bằng...")
    run_experiment_3()

    print(" -> Chạy Thực nghiệm 4: Phân tích Explainable AI, Trích chọn biến & Tái chẩn đoán phần dư...")
    run_experiment_4()

    total_duration = time.time() - start_total_time
    logger.info("================================================================================")
    logger.info(f"HOÀN TẤT TOÀN BỘ PIPELINE TRONG: {total_duration:.2f} GIÂY")
    logger.info("Tất cả hình ảnh đã xuất vào: reports/figures/")
    logger.info("Tất cả bảng dữ liệu đã xuất vào: reports/tables/")
    logger.info("Tất cả nhật ký đã xuất vào: logs/")
    logger.info("================================================================================")

    print("\n" + "="*70)
    print(f"TOÀN BỘ PIPELINE ĐÃ HOÀN TẤT THÀNH CÔNG TRONG {total_duration:.2f}s!")
    print("Các kết quả đã sẵn sàng để tổng hợp vào báo cáo hoàn chỉnh:")
    print(" - Đồ thị: reports/figures/ (5 biểu đồ 300 DPI)")
    print(" - Bảng số liệu: reports/tables/ (5 bảng CSV định lượng)")
    print(" - Nhật ký: logs/ (3 file log)")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
