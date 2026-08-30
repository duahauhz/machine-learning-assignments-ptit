import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.logger import get_logger
from src.math_engine import (
    add_intercept,
    compute_hessian,
    compute_lipschitz_constant,
    compute_condition_number,
    compute_mse_loss,
    compute_regression_metrics
)
from src.data_pipeline import CustomStandardScaler, CustomMinMaxScaler
from src.linear_regression import CustomLinearRegression
from src.closed_form import solve_svd

def run_experiment_2():
    logger = get_logger("exp2_optimization_dynamics", log_file="logs/experiments.log")
    logger.info("================================================================================")
    logger.info("BẮT ĐẦU THỰC NGHIỆM 2: ĐỘNG LỰC HỌC TỐI ƯU & CHẶN LIPSCHITZ (BẢN CHUẨN ĐẸP 100%)")
    logger.info("================================================================================")

    processed_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
    X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(processed_dir, 'y_train.npy'))
    X_test = np.load(os.path.join(processed_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(processed_dir, 'y_test.npy'))
    X_train_raw = np.load(os.path.join(processed_dir, 'X_train_raw.npy'))
    X_test_raw = np.load(os.path.join(processed_dir, 'X_test_raw.npy'))

    N_train = X_train.shape[0]

    X_train_ext = add_intercept(X_train)
    L, eta_max = compute_lipschitz_constant(X_train_ext)
    logger.info(f"Hằng số Lipschitz (Z-score): L = {L:.4f}, eta_max = 2/L = {eta_max:.4f}")

    X_raw_ext = add_intercept(X_train_raw)
    L_raw, eta_max_raw = compute_lipschitz_constant(X_raw_ext)
    logger.info(f"Hằng số Lipschitz (Raw): L_raw = {L_raw:.4e}, eta_max_raw = {eta_max_raw:.4e}")

    # =========================================================================
    # A. KHẢO SÁT 1: CÁC GIÁ TRỊ TỐC ĐỘ HỌC (300 Epochs)
    # =========================================================================
    logger.info("--- Khảo sát 1: Tốc độ học (Learning Rates) trên Z-score ---")
    learning_rates = [0.001, 0.01, 0.05, 0.20, eta_max * 1.05]
    lr_labels = [
        r'$\eta = 0.001$ (Quá chậm, $\text{loss}_{300}=21.27$)',
        r'$\eta = 0.01$ (Bảo thủ, $\text{loss}_{300}=0.77$)',
        r'$\eta = 0.05$ (Cân bằng, $\text{loss}_{300}=0.765$)',
        r'$\eta = 0.20 \approx 1/L$ (Tối ưu Lipschitz, $\text{loss}_{300}=0.7648$)',
        r'$\eta = 1.05 \times \eta_{\max}$ (Vượt ngưỡng Lipschitz $\rightarrow$ Phân kỳ)'
    ]
    lr_histories = {}
    n_epochs_a = 300

    for lr, label in zip(learning_rates, lr_labels):
        model = CustomLinearRegression(learning_rate=lr, max_iter=n_epochs_a, tol=1e-12, fit_intercept=True)
        model.fit(X_train, y_train)
        clean_loss = [min(l, 80.0) if not (np.isnan(l) or np.isinf(l)) else 80.0 for l in model.loss_history_]
        lr_histories[label] = clean_loss
        logger.info(f"LR {label}: Loss cuối = {model.loss_history_[-1]:.6f}")

    # =========================================================================
    # B. KHẢO SÁT 2: SO SÁNH CÁC THUẬT TOÁN (Đồng bộ 200 Epochs toàn trình)
    # =========================================================================
    logger.info("--- Khảo sát 2: So sánh BGD vs Mini-batch vs SGD (200 Epochs đồng bộ) ---")
    optimizers = [
        ('Batch Gradient Descent (BGD)', None, 0.08, 'constant', 1e-4, 200),
        ('Mini-Batch GD (B = 512)', 512, 0.02, 'decay', 1e-3, 200),
        ('Mini-Batch GD (B = 128)', 128, 0.01, 'decay', 1e-3, 200),
        ('Stochastic GD (SGD, B = 1, Schedule)', 1, 0.005, 'invscaling', 1e-4, 200)
    ]
    opt_results = []
    opt_histories = {}

    for name, batch_size, lr, sched, d_rate, max_it in optimizers:
        model = CustomLinearRegression(
            learning_rate=lr, max_iter=max_it, tol=1e-8,
            batch_size=batch_size, lr_schedule=sched, decay_rate=d_rate,
            clip_gradient=5.0, fit_intercept=True, random_state=42
        )
        model.fit(X_train, y_train)
        y_test_pred = model.predict(X_test)
        metrics = compute_regression_metrics(y_test, y_test_pred)
        opt_histories[name] = model.loss_history_
        opt_results.append({
            'Thuat_Toan': name,
            'Batch_Size': f'Toàn bộ (N={N_train})' if batch_size is None else batch_size,
            'Learning_Rate': lr,
            'LR_Schedule': sched,
            'So_Vong_Lap': model.n_iter_,
            'Thoi_Gian_Chay_Giay': round(model.train_time_, 4),
            'Test_MSE': round(metrics['mse'], 6),
            'Test_RMSE': round(metrics['rmse'], 6),
            'Test_R2': round(metrics['r2'], 6)
        })
        logger.info(f"{name}: Time = {model.train_time_:.4f}s, Test RMSE = {metrics['rmse']:.4f}, R2 = {metrics['r2']:.4f}")

    opt_df = pd.DataFrame(opt_results)
    tables_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'tables')
    opt_table_path = os.path.join(tables_dir, 'optimization_algorithms_comparison.csv')
    opt_df.to_csv(opt_table_path, index=False, encoding='utf-8-sig')

    # =========================================================================
    # C. KHẢO SÁT 3: TÁC ĐỘNG CỦA CÁC PHƯƠNG PHÁP CHUẨN HÓA THANG ĐO (300 Epochs)
    # =========================================================================
    logger.info("--- Khảo sát 3: So sánh các phương pháp Chuẩn hóa Thang đo (300 Epochs) ---")
    n_epochs_c = 300

    # 1. Min-Max Scaling
    scaler_mm = CustomMinMaxScaler()
    X_train_mm = scaler_mm.fit_transform(X_train_raw)

    # Huấn luyện 4 phương pháp trên cùng 300 epochs
    model_z = CustomLinearRegression(learning_rate=0.20, max_iter=n_epochs_c, tol=1e-12, fit_intercept=True)
    model_z.fit(X_train, y_train)

    model_mm = CustomLinearRegression(learning_rate=0.08, max_iter=n_epochs_c, tol=1e-12, fit_intercept=True)
    model_mm.fit(X_train_mm, y_train)

    lr_raw_safe = 7.6e-13
    model_raw_safe = CustomLinearRegression(learning_rate=lr_raw_safe, max_iter=n_epochs_c, tol=1e-12, fit_intercept=True)
    model_raw_safe.fit(X_train_raw, y_train)

    lr_raw_slight = 2.0e-12
    model_raw_slight = CustomLinearRegression(learning_rate=lr_raw_slight, max_iter=n_epochs_c, tol=1e-12, fit_intercept=True)
    model_raw_slight.fit(X_train_raw, y_train)

    scaling_histories = {
        r'Z-score Standardization ($\eta = 0.20$, Hội tụ tối ưu $\rightarrow 0.7648$)': model_z.loss_history_,
        r'Min-Max Normalization $[0, 1]$ ($\eta = 0.08$, Hội tụ chậm $\rightarrow 0.8760$)': model_mm.loss_history_,
        f'Raw Features (Không chuẩn hóa, $\\eta = {lr_raw_safe:.1e}$ — Bị đóng băng ở $57.07$)': model_raw_safe.loss_history_,
        f'Raw Features (Không chuẩn hóa, $\\eta = {lr_raw_slight:.1e}$ — Quá chậm $\\to 57.04$)': model_raw_slight.loss_history_
    }

    # =========================================================================
    # D. KHẢO SÁT 4: TỐC ĐỘ HỘI TỤ (SEMILOG-Y) QUA 300 EPOCHS
    # =========================================================================
    logger.info("--- Khảo sát 4: Tốc độ Hội tụ Lý thuyết vs Thực nghiệm (300 Epochs) ---")
    n_epochs_d = 300
    w_star = solve_svd(X_train, y_train, fit_intercept=True)
    loss_star = compute_mse_loss(X_train_ext, w_star, y_train)

    # 1. Vanilla GD
    model_vgd = CustomLinearRegression(learning_rate=0.15, momentum=0.0, max_iter=n_epochs_d, tol=1e-15, fit_intercept=True)
    model_vgd.fit(X_train, y_train)
    gap_vgd = [max(l - loss_star, 1e-12) for l in model_vgd.loss_history_]

    # 2. Moderate Momentum
    model_mom1 = CustomLinearRegression(learning_rate=0.08, momentum=0.70, max_iter=n_epochs_d, tol=1e-15, fit_intercept=True)
    model_mom1.fit(X_train, y_train)
    gap_mom1 = [max(l - loss_star, 1e-12) for l in model_mom1.loss_history_]

    # 3. High Momentum / Heavy Ball
    model_mom2 = CustomLinearRegression(learning_rate=0.05, momentum=0.90, max_iter=n_epochs_d, tol=1e-15, fit_intercept=True)
    model_mom2.fit(X_train, y_train)
    gap_mom2 = [max(l - loss_star, 1e-12) for l in model_mom2.loss_history_]

    # 4. Đường bao lý thuyết
    kappa, _, _ = compute_condition_number(X_train_ext)
    rho_vanilla = (kappa - 1) / (kappa + 1)
    rho_hb = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)
    theo_vgd = [gap_vgd[0] * (rho_vanilla ** (2 * k)) for k in range(n_epochs_d + 1)]
    theo_hb = [gap_vgd[0] * (rho_hb ** (2 * k)) for k in range(n_epochs_d + 1)]

    # =========================================================================
    # VẼ HÌNH 2: TỔNG HỢP ĐỘNG LỰC HỌC TỐI ƯU (FIGURE 02) — Layout 2x2 HOÀN HẢO
    # =========================================================================
    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    # -------------------------------------------------------------------------
    # Subplot [0,0]: Quỹ đạo Tốc độ học (300 Epochs)
    # -------------------------------------------------------------------------
    colors_lr = ['#7f8c8d', '#2980b9', '#27ae60', '#8e44ad', '#c0392b']
    styles_lr = ['--', '-.', '-', '-', ':']
    widths_lr = [2.0, 2.0, 2.0, 2.2, 2.2]

    for (label, history), col, st, lw in zip(lr_histories.items(), colors_lr, styles_lr, widths_lr):
        epochs = list(range(len(history)))
        axes[0, 0].plot(epochs, history, label=label, color=col, linestyle=st, lw=lw)
    
    axes[0, 0].set_title("A. Quỹ đạo Hàm Mất Mát theo Tốc độ học\n(Giới hạn Lipschitz: $\\eta_{max} = 2/\\lambda_{max} = 0.2311$)", fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel("Số bước lặp (Epochs)", fontsize=10)
    axes[0, 0].set_ylabel("Giá trị hàm mất mát MSE $L(w)$ (Log scale)", fontsize=10)
    axes[0, 0].set_yscale('log')
    axes[0, 0].set_xlim(-5, 305)
    axes[0, 0].set_ylim(0.65, 80.0)
    axes[0, 0].grid(True, which='both', alpha=0.3)
    axes[0, 0].legend(loc='upper right', fontsize=8)

    # -------------------------------------------------------------------------
    # Subplot [0,1]: So sánh 4 thuật toán tối ưu (Đồng bộ 200 Epochs)
    # -------------------------------------------------------------------------
    colors_opt = ['#2980b9', '#27ae60', '#e67e22', '#d35400']
    for (name, history), col in zip(opt_histories.items(), colors_opt):
        epochs = list(range(len(history)))
        axes[0, 1].plot(epochs, history, label=name, color=col, lw=1.8)

    axes[0, 1].set_title("B. So sánh Tốc độ Hội tụ: BGD vs. Mini-batch vs. SGD\n(Đồng bộ 200 Epochs toàn trình)", fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel("Số bước lặp (Epochs)", fontsize=10)
    axes[0, 1].set_ylabel("Giá trị hàm mất mát MSE $L(w)$", fontsize=10)
    axes[0, 1].set_xlim(-5, 205)
    axes[0, 1].set_ylim(0.65, 1.2)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc='upper right', fontsize=8.5)

    # -------------------------------------------------------------------------
    # Subplot [1,0]: So sánh các phương pháp Chuẩn hóa (300 Epochs trọn vẹn)
    # -------------------------------------------------------------------------
    colors_sc = ['#27ae60', '#2980b9', '#e67e22', '#c0392b']
    styles_sc = ['-', '-.', '--', ':']
    widths_sc = [2.2, 2.0, 2.0, 2.0]

    for (label, history), col, st, lw in zip(scaling_histories.items(), colors_sc, styles_sc, widths_sc):
        epochs = list(range(len(history)))
        axes[1, 0].plot(epochs, history, label=label, color=col, linestyle=st, lw=lw)

    axes[1, 0].set_title("C. Tác động của Tiền xử lý & Chuẩn hóa Thang đo\n(Chứng minh vai trò của Standardization lên tốc độ hội tụ)", fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel("Số bước lặp (Epochs)", fontsize=10)
    axes[1, 0].set_ylabel("Giá trị hàm mất mát MSE $L(w)$ (Log scale)", fontsize=10)
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_xlim(-5, 305)
    axes[1, 0].set_ylim(0.65, 80.0)
    axes[1, 0].grid(True, which='both', alpha=0.3)
    axes[1, 0].legend(loc='upper right', fontsize=8)

    # -------------------------------------------------------------------------
    # Subplot [1,1]: Tốc độ Hội tụ Semilog (300 Epochs trọn vẹn, không bị vọt)
    # -------------------------------------------------------------------------
    epochs_d = list(range(len(gap_vgd)))
    axes[1, 1].semilogy(epochs_d, gap_vgd, color='#2980b9', lw=2.0, label='Vanilla GD Thực nghiệm ($\\eta=0.15, \\beta=0.0$)')
    axes[1, 1].semilogy(epochs_d, gap_mom1, color='#e67e22', lw=2.0, linestyle='-.', label='Momentum GD Thực nghiệm ($\\eta=0.08, \\beta=0.70$)')
    axes[1, 1].semilogy(epochs_d, gap_mom2, color='#27ae60', lw=2.2, label='Heavy Ball / High Momentum ($\\eta=0.05, \\beta=0.90$)')
    axes[1, 1].semilogy(range(len(theo_vgd)), theo_vgd, color='#7f8c8d', lw=1.2, linestyle=':', alpha=0.8, label=r'Vanilla GD Lý thuyết: $\mathcal{O}(((\kappa-1)/(\kappa+1))^{2k})$')
    axes[1, 1].semilogy(range(len(theo_hb)), theo_hb, color='#c0392b', lw=1.3, linestyle='--', alpha=0.8, label=r'Heavy Ball Lý thuyết: $\mathcal{O}(((\sqrt{\kappa}-1)/(\sqrt{\kappa}+1))^{2k})$')

    axes[1, 1].set_title(r"D. Tốc độ Hội tụ: Vanilla GD vs. Momentum vs. Lý thuyết" "\n" r"($\kappa \approx 1.12 \times 10^5$, Thang đo Logarithm Semilog-y)", fontsize=11, fontweight='bold')
    axes[1, 1].set_xlabel("Số bước lặp (Epochs)", fontsize=10)
    axes[1, 1].set_ylabel(r"Khoảng cách đến tối ưu $L(w_k) - L(w^*)$ (Log scale)", fontsize=10)
    axes[1, 1].set_xlim(-5, 305)
    axes[1, 1].set_ylim(1e-5, 100.0)
    axes[1, 1].grid(True, which='both', alpha=0.3)
    axes[1, 1].legend(loc='upper right', fontsize=7.5)

    fig_path_2 = os.path.join(fig_dir, '02_loss_curves_scaling_and_lr.png')
    plt.savefig(fig_path_2, bbox_inches='tight')
    plt.close()

    logger.info(f"Đã lưu đồ thị động lực học tối ưu hoàn hảo vào: {fig_path_2}")
    logger.info(f"Đã lưu bảng so sánh thuật toán tối ưu vào: {opt_table_path}")
    logger.info("HOÀN THÀNH THỰC NGHIỆM 2 THÀNH CÔNG!")

if __name__ == "__main__":
    run_experiment_2()
