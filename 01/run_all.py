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

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.logger import get_logger
from tests.test_gradient_check import test_gradient_check
from tests.test_hessian_psd import test_hessian_psd
from tests.test_closed_form_parity import test_closed_form_parity
from experiments.exp1_data_and_scaling import run_experiment_1
from experiments.exp2_optimization_dynamics import run_experiment_2
from experiments.exp3_closed_form_benchmark import run_experiment_3
from experiments.exp4_xai_and_diagnostics import run_experiment_4

def main():
    logger = get_logger("pipeline_execution", log_file="logs/pipeline_execution.log")
    start_total_time = time.time()

    logger.info("================================================================================")
    logger.info("KHỞI CHẠY TOÀN BỘ PIPELINE THỰC NGHIỆM VÀ KIỂM THỬ BÀI 1 (ONLINE NEWS)")
    logger.info("================================================================================")

    # ---------------------------------------------------------
    # 1. GIAI ĐOẠN 1: UNIT TESTS TOÁN HỌC & TÍNH ĐÚNG ĐẮN
    # ---------------------------------------------------------
    print("\n[PHẦN 1/2] Đang chạy bộ kiểm thử toán học (Unit Tests)...")
    logger.info("[PHẦN 1/2] Đang chạy bộ kiểm thử toán học (Unit Tests)...")

    try:
        test_gradient_check()
        test_hessian_psd()
        test_closed_form_parity()
        print("--> TẤT CẢ UNIT TESTS TOÁN HỌC ĐÃ ĐẠT CHUẨN (PASS 100%)!\n")
        logger.info("TẤT CẢ UNIT TESTS TOÁN HỌC ĐÃ ĐẠT CHUẨN (PASS 100%)!")
    except Exception as e:
        logger.error(f"Lỗi kiểm thử toán học: {e}", exc_info=True)
        print(f"XẢY RA LỖI TRONG QUÁ TRÌNH TEST: {e}")
        sys.exit(1)

    # ---------------------------------------------------------
    # 2. GIAI ĐOẠN 2: THỰC NGHIỆM & TRỰC QUAN HÓA XAI
    # ---------------------------------------------------------
    print("[PHẦN 2/2] Đang chạy các kịch bản thực nghiệm khoa học...")
    logger.info("[PHẦN 2/2] Đang chạy các kịch bản thực nghiệm khoa học...")

    print(" -> Chạy Thực nghiệm 1: Biểu diễn dữ liệu & Chuẩn hóa thang đo...")
    run_experiment_1()

    print(" -> Chạy Thực nghiệm 2: Động lực học tối ưu & Chặn Lipschitz...")
    run_experiment_2()

    print(" -> Chạy Thực nghiệm 3: Đối chứng công bằng với Nghiệm giải tích...")
    run_experiment_3()

    print(" -> Chạy Thực nghiệm 4: Phân tích Explainable AI & Chẩn đoán phần dư...")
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
    print(" - Đồ thị: reports/figures/ (5 biểu đồ)")
    print(" - Bảng số liệu: reports/tables/ (5 bảng)")
    print(" - Nhật ký: logs/ (3 file log)")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
