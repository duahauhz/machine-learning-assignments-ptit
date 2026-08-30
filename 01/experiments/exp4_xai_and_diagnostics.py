import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.logger import get_logger
from src.closed_form import ClosedFormLinearRegression
from src.statistical_inference import compute_parameter_statistics, compute_vif
from src.xai_engine import get_global_feature_importance, explain_local_prediction

def run_experiment_4():
    logger = get_logger("exp4_xai_and_diagnostics", log_file="logs/experiments.log")
    logger.info("================================================================================")
    logger.info("BẮT ĐẦU THỰC NGHIỆM 4: EXPLAINABLE AI (XAI) & CHẨN ĐOÁN PHẦN DƯ GAUSS-MARKOV")
    logger.info("================================================================================")

    # 1. Load dữ liệu và tên đặc trưng
    processed_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
    tables_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'tables')

    X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(processed_dir, 'y_train.npy'))
    X_test = np.load(os.path.join(processed_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(processed_dir, 'y_test.npy'))

    with open(os.path.join(processed_dir, 'feature_names.json'), 'r', encoding='utf-8') as f:
        feature_names = json.load(f)

    # Huấn luyện mô hình chuẩn SVD
    model = ClosedFormLinearRegression(method='svd', fit_intercept=True)
    model.fit(X_train, y_train)
    w_opt = model.w_
    coef = model.coef_
    intercept = model.intercept_

    # =========================================================================
    # A. SUY DIỄN THỐNG KÊ (t-test, p-values, và VIF)
    # =========================================================================
    logger.info("--- 1. Tính toán Thống kê suy diễn (SE, t-statistic, p-value) ---")
    stats_df = compute_parameter_statistics(X_train, y_train, w_opt, feature_names=feature_names, fit_intercept=True)
    stats_table_path = os.path.join(tables_dir, 'statistical_inference_p_values.csv')
    stats_df.to_csv(stats_table_path, index=False, encoding='utf-8-sig')
    
    n_sig = stats_df['Is_Significant'].sum()
    logger.info(f"Tổng số thuộc tính có ý nghĩa thống kê (p < 0.05): {n_sig}/{len(stats_df)} đặc trưng.")
    logger.info(f"Đã lưu bảng kiểm định p-values vào: {stats_table_path}")

    logger.info("--- 2. Tính toán Đa cộng tuyến (VIF) ---")
    vif_df = compute_vif(X_train, feature_names=feature_names)
    vif_table_path = os.path.join(tables_dir, 'vif_multicollinearity.csv')
    vif_df.to_csv(vif_table_path, index=False, encoding='utf-8-sig')
    
    n_high_vif = int((vif_df['VIF'] > 10).sum())
    logger.info(f"Top 5 biến có VIF cao nhất:\n{vif_df.head(5)}")
    logger.info(f"Số biến có VIF > 10 (đa cộng tuyến đáng kể): {n_high_vif}/{len(vif_df)}")
    logger.info(f"Đã lưu bảng VIF vào: {vif_table_path}")
    
    # ⚠️ CẢNH BÁO VỀ ĐA CỘNG TUYẾN
    logger.info("⚠️  LƯU Ý ĐA CỘNG TUYẾN: Các biến có VIF > 10 cho thấy hệ số hồi quy (beta) "
                "KHÔNG ỔN ĐỊNH — giá trị và chiều hướng có thể thay đổi đáng kể khi thêm/bớt biến. "
                "Diễn giải nhân quả dựa trên beta của các biến VIF cao là KHÔNG TIN CẬY.")

    # =========================================================================
    # B. GLOBAL FEATURE IMPORTANCE (HÌNH 03) — Có gắn cờ VIF
    # =========================================================================
    logger.info("--- 3. Phân tích Tầm quan trọng Đặc trưng Toàn cục (Global XAI) ---")
    global_df = get_global_feature_importance(coef, feature_names)
    global_table_path = os.path.join(tables_dir, 'global_feature_importance.csv')
    
    # Gắn cờ VIF cho từng đặc trưng
    vif_dict = dict(zip(vif_df['Feature'], vif_df['VIF']))
    global_df['VIF'] = global_df['Feature'].map(vif_dict).fillna(0)
    global_df['VIF_Warning'] = global_df['VIF'].apply(lambda v: '⚠️ VIF>10 (bất ổn định)' if v > 10 else 'OK')
    global_df.to_csv(global_table_path, index=False, encoding='utf-8-sig')

    # Vẽ biểu đồ Top 15 — đánh dấu biến VIF cao bằng viền đỏ
    top_global = global_df.head(15).sort_values(by='Coefficient', ascending=True)

    plt.figure(figsize=(12, 8), dpi=300)
    colors = []
    edge_colors = []
    for _, row in top_global.iterrows():
        if row['VIF'] > 10:
            colors.append('#ffcccc' if row['Coefficient'] < 0 else '#ccffcc')
            edge_colors.append('#ff0000')
        else:
            colors.append('#e74c3c' if row['Coefficient'] < 0 else '#2ecc71')
            edge_colors.append('black')
    
    bars = plt.barh(top_global['Feature'], top_global['Coefficient'], 
                    color=colors, edgecolor=edge_colors, alpha=0.85, linewidth=1.5)
    
    plt.axvline(0, color='black', linestyle='--', lw=1.2)
    plt.title("Top 15 Thuộc Tính Có Ảnh Hưởng Lớn Nhất (Global Feature Importance)\n"
              "Hệ số $\\beta_j$ trên Z-score | Viền đỏ = VIF > 10 (hệ số bất ổn định)",
              fontsize=12, fontweight='bold')
    plt.xlabel("Hệ số hồi quy chuẩn hóa (Standardized Beta)", fontsize=10)
    plt.ylabel("Thuộc tính bài báo (Features)", fontsize=10)
    plt.grid(True, axis='x', alpha=0.3)

    # Thêm nhãn giá trị + cảnh báo VIF
    for bar, (_, row) in zip(bars, top_global.iterrows()):
        width = bar.get_width()
        ha = 'left' if width >= 0 else 'right'
        offset = 0.005 if width >= 0 else -0.005
        vif_tag = " ⚠" if row['VIF'] > 10 else ""
        plt.text(width + offset, bar.get_y() + bar.get_height()/2, 
                 f"{width:+.3f}{vif_tag}", va='center', ha=ha, fontsize=9, fontweight='bold')

    fig_path_3 = os.path.join(fig_dir, '03_global_feature_importance_bar.png')
    plt.savefig(fig_path_3, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu biểu đồ Global Feature Importance vào: {fig_path_3}")

    # =========================================================================
    # C. LOCAL FEATURE ATTRIBUTION (WATERFALL / BREAKDOWN) (HÌNH 04)
    # =========================================================================
    logger.info("--- 4. Phân tích Đóng góp Cục bộ (Local XAI Attribution) ---")
    mean_X = np.mean(X_train, axis=0) # = 0 do đã chuẩn hóa Z-score

    # Chọn 1 bài báo có lượt dự đoán cao (Viral) và 1 bài báo dự đoán thấp (Flop)
    z_preds_test = model.predict(X_test)
    viral_idx = int(np.argmax(z_preds_test))
    flop_idx = int(np.argmin(z_preds_test))

    viral_exp = explain_local_prediction(X_test[viral_idx], coef, intercept, mean_X, feature_names, top_k=6)
    flop_exp = explain_local_prediction(X_test[flop_idx], coef, intercept, mean_X, feature_names, top_k=6)

    logger.info(f"Bài báo Viral (#{viral_idx}): z_pred = {viral_exp['predicted_val']:.2f}, baseline = {viral_exp['baseline']:.2f}, delta = {viral_exp['total_delta']:+.2f}")
    logger.info(f"Bài báo Flop (#{flop_idx}): z_pred = {flop_exp['predicted_val']:.2f}, baseline = {flop_exp['baseline']:.2f}, delta = {flop_exp['total_delta']:+.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

    # Subplot 1: Bài báo Viral
    v_top = pd.concat([viral_exp['top_positive'].head(4), viral_exp['top_negative'].head(3)]).sort_values(by='Contribution', ascending=True)
    v_colors = ['#e74c3c' if c < 0 else '#2ecc71' for c in v_top['Contribution']]
    axes[0].barh(v_top['Feature'], v_top['Contribution'], color=v_colors, edgecolor='black', alpha=0.85)
    axes[0].axvline(0, color='black', linestyle='--', lw=1)
    axes[0].set_title(f"A. Bài báo Dự đoán Tương tác Cao (Viral Article #{viral_idx})\nDự đoán: z = {viral_exp['predicted_val']:.2f} (Baseline = {viral_exp['baseline']:.2f}, $\\Delta$ = {viral_exp['total_delta']:+.2f})", fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Mức đóng góp vào độ lệch dự đoán ($w_j \\Delta x_{ij}$)")
    axes[0].grid(True, axis='x', alpha=0.3)

    # Subplot 2: Bài báo Flop
    f_top = pd.concat([flop_exp['top_positive'].head(3), flop_exp['top_negative'].head(4)]).sort_values(by='Contribution', ascending=True)
    f_colors = ['#e74c3c' if c < 0 else '#2ecc71' for c in f_top['Contribution']]
    axes[1].barh(f_top['Feature'], f_top['Contribution'], color=f_colors, edgecolor='black', alpha=0.85)
    axes[1].axvline(0, color='black', linestyle='--', lw=1)
    axes[1].set_title(f"B. Bài báo Dự đoán Tương tác Thấp (Flop Article #{flop_idx})\nDự đoán: z = {flop_exp['predicted_val']:.2f} (Baseline = {flop_exp['baseline']:.2f}, $\\Delta$ = {flop_exp['total_delta']:+.2f})", fontsize=11, fontweight='bold')
    axes[1].set_xlabel("Mức đóng góp vào độ lệch dự đoán ($w_j \\Delta x_{ij}$)")
    axes[1].grid(True, axis='x', alpha=0.3)

    fig_path_4 = os.path.join(fig_dir, '04_local_waterfall_attribution.png')
    plt.savefig(fig_path_4, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu biểu đồ Local Attribution vào: {fig_path_4}")

    # =========================================================================
    # D. CHẨN ĐOÁN PHẦN DƯ GAUSS-MARKOV (HÌNH 05) — Phân tích trung thực
    # =========================================================================
    logger.info("--- 5. Chẩn đoán Phần dư Gauss-Markov (Residual vs. Fitted) ---")
    train_fitted = model.predict(X_train)
    train_residuals = y_train - train_fitted

    mean_res = np.mean(train_residuals)
    std_res = np.std(train_residuals)
    logger.info(f"Kỳ vọng phần dư E[r]: {mean_res:.6e} (Thỏa mãn E[r] ~ 0)")
    logger.info(f"Độ lệch chuẩn phần dư: {std_res:.6f}")

    # Kiểm định Jarque-Bera cho chuẩn tắc
    jb_stat, jb_pvalue = sp_stats.jarque_bera(train_residuals)
    logger.info(f"Kiểm định Jarque-Bera: JB = {jb_stat:.2f}, p-value = {jb_pvalue:.4e}")
    if jb_pvalue < 0.05:
        logger.info("⚠️  Jarque-Bera bác bỏ H0 (p < 0.05): Phần dư KHÔNG tuân theo phân phối chuẩn hoàn hảo.")
        logger.info("   → Điều này phổ biến với dữ liệu lớn (N>30000). Mô hình tuyến tính vẫn có thể hữu ích dù phần dư không hoàn toàn Gaussian.")
    else:
        logger.info("✅  Jarque-Bera KHÔNG bác bỏ H0: Phần dư gần phân phối chuẩn.")

    # Phân tích tính phi tuyến của đường xu hướng
    poly_fit = np.poly1d(np.polyfit(train_fitted, train_residuals, deg=2))
    grid_fit = np.linspace(np.min(train_fitted), np.max(train_fitted), 200)
    poly_vals = poly_fit(grid_fit)
    max_trend_deviation = float(np.max(np.abs(poly_vals)))
    logger.info(f"Độ lệch lớn nhất của đường xu hướng phần dư so với 0: {max_trend_deviation:.4f}")
    if max_trend_deviation > 0.5:
        logger.info("⚠️  Phát hiện CẤU TRÚC PHI TUYẾN đáng kể trong phần dư — đường xu hướng cong xuống ở vùng fitted values cao.")
        logger.info("   → Gợi ý: Mô hình tuyến tính chưa nắm bắt hết mối quan hệ phi tuyến. Basis expansion (Bài 2) có thể cải thiện.")
    else:
        logger.info("✅  Đường xu hướng phần dư gần phẳng — quan hệ tuyến tính được nắm bắt tương đối tốt.")

    # Vẽ hình 05
    plt.figure(figsize=(10, 6), dpi=300)
    plt.scatter(train_fitted, train_residuals, alpha=0.25, color='#2980b9', edgecolors='none', s=15)
    plt.axhline(0, color='red', linestyle='--', lw=2.0, label='Đường trung tính sai số = 0')
    plt.plot(grid_fit, poly_vals, color='darkorange', lw=2.5, label='Đường xu hướng phần dư (Polynomial deg=2)')

    plt.title("Chẩn đoán Phần dư: Residuals vs. Fitted Values (Gauss-Markov Check)\n"
              "Kiểm tra tính đồng phương sai (Homoscedasticity) & Quan hệ tuyến tính",
              fontsize=11, fontweight='bold')
    plt.xlabel("Giá trị dự đoán (Fitted Values $\\hat{z}$)", fontsize=10)
    plt.ylabel("Phần dư (Residuals $r = z - \\hat{z}$)", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize=10)

    fig_path_5 = os.path.join(fig_dir, '05_residual_vs_fitted_homoscedasticity.png')
    plt.savefig(fig_path_5, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu biểu đồ Residual vs Fitted vào: {fig_path_5}")
    logger.info("HOÀN THÀNH THỰC NGHIỆM 4 THÀNH CÔNG!")

if __name__ == "__main__":
    run_experiment_4()
