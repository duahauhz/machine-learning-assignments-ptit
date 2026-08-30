import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge as SklearnRidge, Lasso as SklearnLasso, ElasticNet as SklearnElasticNet

from src.logger import get_logger
from src.data_pipeline import load_and_clean_data, chronological_split, apply_target_transform, CustomStandardScaler
from src.basis_expansion import CustomBasisExpansion
from src.regularization import CustomOLS, CustomRidgeRegression, CustomLassoRegression, CustomElasticNet
from src.cross_validation import grid_search_ridge_cv, grid_search_lasso_cv
from src.math_engine import compute_regression_metrics, condition_number, r2_score

def run_experiment_3():
    """
    Thực nghiệm 3: Quy trình Lựa chọn Siêu tham số Không Rò rỉ (5-Fold Time-Series CV) & Đối chứng Công bằng
    Đầu ra:
    - Bảng 1: reports/tables/cross_validation_tuning_results.csv
    - Bảng 2: reports/tables/fair_benchmark_test_results.csv
    - Hình: reports/figures/03_coefficient_stability_and_sparsity.png
    """
    logger = get_logger("experiments", log_file="logs/experiments.log")
    logger.info("=" * 80)
    logger.info("BẮT ĐẦU THỰC NGHIỆM 3: MODEL SELECTION & FAIR BENCHMARK (5-FOLD TIME-SERIES CV)")
    logger.info("=" * 80)

    data_path = os.path.join("data", "raw", "OnlineNewsPopularity.csv")
    X_df, y_raw, feature_cols = load_and_clean_data(data_path)
    y_log = apply_target_transform(y_raw.values)
    X_raw = X_df.values

    # Chronological Split: Train (31,715) vs Test (7,929)
    X_train_raw, X_test_raw, y_train, y_test = chronological_split(X_raw, y_log, train_ratio=0.8)

    # ---------------------------------------------------------
    # 1. TIỀN XỬ LÝ & LƯU TRỮ CÁC CẤP ĐỘ CƠ SỞ
    # ---------------------------------------------------------
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    np.save(os.path.join(processed_dir, "y_train.npy"), y_train)
    np.save(os.path.join(processed_dir, "y_test.npy"), y_test)

    basis_data = {}
    for lvl in [0, 1, 2, 3]:
        be = CustomBasisExpansion(level=lvl)
        Phi_tr = be.fit_transform(X_train_raw, feature_cols)
        Phi_te = be.transform(X_test_raw)
        
        scaler = CustomStandardScaler()
        Phi_tr_scaled = scaler.fit_transform(Phi_tr)
        Phi_te_scaled = scaler.transform(Phi_te)

        np.save(os.path.join(processed_dir, f"X_train_level{lvl}.npy"), Phi_tr_scaled)
        np.save(os.path.join(processed_dir, f"X_test_level{lvl}.npy"), Phi_te_scaled)
        
        with open(os.path.join(processed_dir, f"feature_names_level{lvl}.json"), "w", encoding="utf-8") as f:
            json.dump(be.feature_names_out_, f, ensure_ascii=False, indent=2)

        basis_data[lvl] = {
            "train": Phi_tr_scaled,
            "test": Phi_te_scaled,
            "names": be.feature_names_out_
        }

    # ---------------------------------------------------------
    # 2. GRID SEARCH TÌM LAMBDA* TRÊN TẬP TRAIN (5-FOLD TIME-SERIES CV)
    # ---------------------------------------------------------
    logger.info("\n--- BẮT ĐẦU 5-FOLD TIME-SERIES CV TÌM SIÊU THAM SỐ TỐI ƯU ---")
    ridge_alphas = np.logspace(-2, 4, 30)
    lasso_alphas = np.logspace(-4, 0, 25)

    cv_results = []
    best_configs = {}

    for lvl in [0, 1, 2, 3]:
        logger.info(f"\n>> Đang quét CV trên Không gian Level {lvl} (M = {basis_data[lvl]['train'].shape[1]})...")
        X_tr = basis_data[lvl]["train"]

        # A. Tuning Ridge
        t0 = time.time()
        best_alpha_ridge, df_ridge_cv = grid_search_ridge_cv(X_tr, y_train, ridge_alphas, n_splits=5)
        t_ridge = time.time() - t0
        best_ridge_row = df_ridge_cv.loc[df_ridge_cv["alpha"] == best_alpha_ridge].iloc[0]
        logger.info(f"   [Level {lvl} Ridge] Best alpha: {best_alpha_ridge:.4f} | CV R2: {best_ridge_row['CV_R2']:.4f} | Time: {t_ridge:.3f}s")
        
        cv_results.append({
            "Level": lvl,
            "Model": "Ridge",
            "Best_Alpha": best_alpha_ridge,
            "CV_R2": best_ridge_row["CV_R2"],
            "CV_RMSE": best_ridge_row["CV_RMSE"],
            "CV_MAE": best_ridge_row["CV_MAE"],
            "Sparsity_Percent": 0.0,
            "Tuning_Time_Sec": t_ridge
        })

        # B. Tuning LASSO
        t0 = time.time()
        best_alpha_lasso, df_lasso_cv = grid_search_lasso_cv(X_tr, y_train, lasso_alphas, n_splits=5, max_iter=500, tol=1e-4)
        t_lasso = time.time() - t0
        best_lasso_row = df_lasso_cv.loc[df_lasso_cv["alpha"] == best_alpha_lasso].iloc[0]
        logger.info(f"   [Level {lvl} LASSO] Best alpha: {best_alpha_lasso:.6f} | CV R2: {best_lasso_row['CV_R2']:.4f} | Sparsity: {best_lasso_row['Sparsity_Percent']:.1f}% | Time: {t_lasso:.3f}s")

        cv_results.append({
            "Level": lvl,
            "Model": "LASSO",
            "Best_Alpha": best_alpha_lasso,
            "CV_R2": best_lasso_row["CV_R2"],
            "CV_RMSE": best_lasso_row["CV_RMSE"],
            "CV_MAE": best_lasso_row["CV_MAE"],
            "Sparsity_Percent": best_lasso_row["Sparsity_Percent"],
            "Tuning_Time_Sec": t_lasso
        })

        best_configs[lvl] = {
            "ridge_alpha": best_alpha_ridge,
            "lasso_alpha": best_alpha_lasso
        }

    df_cv_summary = pd.DataFrame(cv_results)
    os.makedirs(os.path.join("reports", "tables"), exist_ok=True)
    df_cv_summary.to_csv(os.path.join("reports", "tables", "cross_validation_tuning_results.csv"), index=False)
    logger.info("Đã lưu kết quả Cross-Validation vào: reports/tables/cross_validation_tuning_results.csv")

    # ---------------------------------------------------------
    # 3. ĐỐI CHỨNG CÔNG BẰNG TRÊN TẬP HOLD-OUT TEST (SEALED EVALUATION)
    # ---------------------------------------------------------
    logger.info("\n--- MỞ TẬP TEST ĐÁNH GIÁ ĐỐI CHỨNG CÔNG BẰNG ĐA CHIỀU ---")
    benchmark_records = []
    coef_profiles = {}

    # 1. Baseline Linear OLS (Bài 1)
    ols_baseline = CustomOLS().fit(basis_data[0]["train"], y_train)
    p_tr = ols_baseline.predict(basis_data[0]["train"])
    p_te = ols_baseline.predict(basis_data[0]["test"])
    m_tr = compute_regression_metrics(y_train, p_tr)
    m_te = compute_regression_metrics(y_test, p_te)
    coef_profiles["OLS_Level0"] = ols_baseline.coef_
    
    benchmark_records.append({
        "Model_Configuration": "1. Baseline Linear OLS (Problem 1)",
        "Basis_Level": "Level 0 (d=55)",
        "Num_Features": 55,
        "Train_R2": m_tr["R2"],
        "Test_R2": m_te["R2"],
        "Test_RMSE_Log": m_te["RMSE"],
        "Test_MAE_Log": m_te["MAE"],
        "Test_MAE_Raw": m_te["Raw_MAE"],
        "Test_MedAE_Raw": m_te["Raw_MedAE"],
        "Sparsity_%": 0.0,
        "Coef_Var": float(np.var(ols_baseline.coef_))
    })

    # 2. OLS trên Không gian Mở rộng Level 1, 2, 3
    for lvl in [1, 2, 3]:
        ols_lvl = CustomOLS().fit(basis_data[lvl]["train"], y_train)
        p_tr = ols_lvl.predict(basis_data[lvl]["train"])
        p_te = ols_lvl.predict(basis_data[lvl]["test"])
        m_tr = compute_regression_metrics(y_train, p_tr)
        m_te = compute_regression_metrics(y_test, p_te)
        coef_profiles[f"OLS_Level{lvl}"] = ols_lvl.coef_

        benchmark_records.append({
            "Model_Configuration": f"2. Unregularized OLS (Level {lvl})",
            "Basis_Level": f"Level {lvl} (d={basis_data[lvl]['train'].shape[1]})",
            "Num_Features": basis_data[lvl]["train"].shape[1],
            "Train_R2": m_tr["R2"],
            "Test_R2": m_te["R2"],
            "Test_RMSE_Log": m_te["RMSE"],
            "Test_MAE_Log": m_te["MAE"],
            "Test_MAE_Raw": m_te["Raw_MAE"],
            "Test_MedAE_Raw": m_te["Raw_MedAE"],
            "Sparsity_%": 0.0,
            "Coef_Var": float(np.var(ols_lvl.coef_))
        })

    # 3. Custom Ridge Regression trên Level 1, 2, 3
    for lvl in [1, 2, 3]:
        best_a = best_configs[lvl]["ridge_alpha"]
        ridge = CustomRidgeRegression(alpha=best_a).fit(basis_data[lvl]["train"], y_train)
        p_tr = ridge.predict(basis_data[lvl]["train"])
        p_te = ridge.predict(basis_data[lvl]["test"])
        m_tr = compute_regression_metrics(y_train, p_tr)
        m_te = compute_regression_metrics(y_test, p_te)
        coef_profiles[f"Ridge_Level{lvl}"] = ridge.coef_

        benchmark_records.append({
            "Model_Configuration": f"3. Custom Ridge (lambda={best_a:.2f})",
            "Basis_Level": f"Level {lvl} (d={basis_data[lvl]['train'].shape[1]})",
            "Num_Features": basis_data[lvl]["train"].shape[1],
            "Train_R2": m_tr["R2"],
            "Test_R2": m_te["R2"],
            "Test_RMSE_Log": m_te["RMSE"],
            "Test_MAE_Log": m_te["MAE"],
            "Test_MAE_Raw": m_te["Raw_MAE"],
            "Test_MedAE_Raw": m_te["Raw_MedAE"],
            "Sparsity_%": 0.0,
            "Coef_Var": float(np.var(ridge.coef_))
        })

    # 4. Custom LASSO Regression trên Level 1, 2, 3
    for lvl in [1, 2, 3]:
        best_a = best_configs[lvl]["lasso_alpha"]
        lasso = CustomLassoRegression(alpha=best_a, max_iter=1000, tol=1e-4).fit(basis_data[lvl]["train"], y_train)
        p_tr = lasso.predict(basis_data[lvl]["train"])
        p_te = lasso.predict(basis_data[lvl]["test"])
        m_tr = compute_regression_metrics(y_train, p_tr)
        m_te = compute_regression_metrics(y_test, p_te)
        sparsity = float(np.mean(np.abs(lasso.coef_) <= 1e-6) * 100.0)
        coef_profiles[f"LASSO_Level{lvl}"] = lasso.coef_

        benchmark_records.append({
            "Model_Configuration": f"4. Custom LASSO (lambda={best_a:.4f})",
            "Basis_Level": f"Level {lvl} (d={basis_data[lvl]['train'].shape[1]})",
            "Num_Features": basis_data[lvl]["train"].shape[1],
            "Train_R2": m_tr["R2"],
            "Test_R2": m_te["R2"],
            "Test_RMSE_Log": m_te["RMSE"],
            "Test_MAE_Log": m_te["MAE"],
            "Test_MAE_Raw": m_te["Raw_MAE"],
            "Test_MedAE_Raw": m_te["Raw_MedAE"],
            "Sparsity_%": sparsity,
            "Coef_Var": float(np.var(lasso.coef_))
        })

    # 5. Custom Elastic Net trên Level 1 (l1_ratio = 0.5)
    enet = CustomElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=1000).fit(basis_data[1]["train"], y_train)
    p_tr = enet.predict(basis_data[1]["train"])
    p_te = enet.predict(basis_data[1]["test"])
    m_tr = compute_regression_metrics(y_train, p_tr)
    m_te = compute_regression_metrics(y_test, p_te)
    sparsity = float(np.mean(np.abs(enet.coef_) <= 1e-6) * 100.0)
    coef_profiles["ElasticNet_Level1"] = enet.coef_

    benchmark_records.append({
        "Model_Configuration": "5. Custom Elastic Net (alpha=0.005, ratio=0.5)",
        "Basis_Level": f"Level 1 (d={basis_data[1]['train'].shape[1]})",
        "Num_Features": basis_data[1]["train"].shape[1],
        "Train_R2": m_tr["R2"],
        "Test_R2": m_te["R2"],
        "Test_RMSE_Log": m_te["RMSE"],
        "Test_MAE_Log": m_te["MAE"],
        "Test_MAE_Raw": m_te["Raw_MAE"],
        "Test_MedAE_Raw": m_te["Raw_MedAE"],
        "Sparsity_%": sparsity,
        "Coef_Var": float(np.var(enet.coef_))
    })

    # 6. Scikit-Learn Benchmark (Level 1 Ridge & LASSO)
    # Lưu ý: Sklearn Ridge phạt 0.5 * alpha_sk * ||w||_2^2 => alpha_sk = 2 * N * lambda_custom
    N_tr = len(y_train)
    sk_ridge = SklearnRidge(alpha=2 * N_tr * best_configs[1]["ridge_alpha"], fit_intercept=True).fit(basis_data[1]["train"], y_train)
    sk_preds = sk_ridge.predict(basis_data[1]["test"])
    sk_m = compute_regression_metrics(y_test, sk_preds)

    benchmark_records.append({
        "Model_Configuration": "6. Scikit-Learn Ridge (Đối chứng)",
        "Basis_Level": f"Level 1 (d={basis_data[1]['train'].shape[1]})",
        "Num_Features": basis_data[1]["train"].shape[1],
        "Train_R2": r2_score(y_train, sk_ridge.predict(basis_data[1]["train"])),
        "Test_R2": sk_m["R2"],
        "Test_RMSE_Log": sk_m["RMSE"],
        "Test_MAE_Log": sk_m["MAE"],
        "Test_MAE_Raw": sk_m["Raw_MAE"],
        "Test_MedAE_Raw": sk_m["Raw_MedAE"],
        "Sparsity_%": 0.0,
        "Coef_Var": float(np.var(sk_ridge.coef_))
    })

    df_benchmark = pd.DataFrame(benchmark_records)
    csv_bench_path = os.path.join("reports", "tables", "fair_benchmark_test_results.csv")
    df_benchmark.to_csv(csv_bench_path, index=False)
    logger.info(f"Đã lưu bảng Benchmark đối chứng công bằng vào: {csv_bench_path}")

    # ---------------------------------------------------------
    # 4. VẼ BIỂU ĐỒ ĐỘ ỔN ĐỊNH HỆ SỐ & ĐỘ THƯA
    # ---------------------------------------------------------
    os.makedirs(os.path.join("reports", "figures"), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    # Subplot 1: So sánh phân phối trọng số giữa OLS, Ridge và LASSO trên Level 1
    w_ols = coef_profiles["OLS_Level1"]
    w_ridge = coef_profiles["Ridge_Level1"]
    w_lasso = coef_profiles["LASSO_Level1"]
    x_feat = np.arange(len(w_ols))

    # OLS: Màu đỏ mỏng thể hiện sự dao động bất ổn định cực lớn
    ax1.plot(x_feat, w_ols, color='#d62728', alpha=0.5, label=f'OLS (Phương sai = {np.var(w_ols):.4f})', linewidth=1.2)
    
    # Ridge L2: Màu xanh dương nét liền đậm có markers tròn
    ax1.plot(x_feat, w_ridge, color='#1f77b4', linestyle='-', linewidth=2.2, alpha=0.85, 
             marker='o', markersize=3.5, markevery=4, label=f'Ridge $L_2$ (Phương sai = {np.var(w_ridge):.4f})')
    
    # LASSO L1: Màu xanh lá nét đứt đậm có markers vuông
    ax1.plot(x_feat, w_lasso, color='#2ca02c', linestyle='--', linewidth=2.2, alpha=0.95, 
             marker='s', markersize=3.5, markevery=4, label=f'LASSO $L_1$ (Phương sai = {np.var(w_lasso):.4f})')
    
    ax1.set_title("Độ Ổn Định Hệ Số Trọng Số (Coefficient Stability)", fontsize=11, fontweight='bold', pad=10)
    ax1.set_xlabel("Chỉ số Đặc trưng $j$", fontsize=10, fontweight='bold')
    ax1.set_ylabel("Giá trị Trọng số $w_j$", fontsize=10, fontweight='bold')
    ax1.set_ylim(-3.5, 4.5)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95, fontsize=9)
    ax1.axhline(0, color='black', linestyle=':', linewidth=1.0)

    # Subplot 2: Tỷ lệ thưa (Sparsity Rate %) và Test R^2 của các cấu hình
    models_to_plot = df_benchmark.iloc[[0, 1, 4, 7, 10]].copy()
    labels = ["OLS L0", "OLS L1", "Ridge L1", "LASSO L1", "ElasticNet L1"]
    test_r2_vals = models_to_plot["Test_R2"].values
    sparsity_vals = models_to_plot["Sparsity_%"].values

    x_pos = np.arange(len(labels))
    width = 0.35

    rects1 = ax2.bar(x_pos - width/2, test_r2_vals * 100, width, label='Test $R^2$ (%)', color='#3b528b', alpha=0.85)
    ax2_twin = ax2.twinx()
    rects2 = ax2_twin.bar(x_pos + width/2, sparsity_vals, width, label='Độ thưa Sparsity (%)', color='#5ec962', alpha=0.85)

    ax2.set_ylabel('Test $R^2$ (%)', color='#3b528b', fontsize=10, fontweight='bold')
    ax2_twin.set_ylabel('Tỷ lệ đặc trưng bị triệt tiêu về 0 (%)', color='#2ca02c', fontsize=10, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontweight='bold')
    ax2.set_title("Đánh Đổi Hiệu Năng & Độ Tinh Gọn (Performance vs. Sparsity)", fontsize=11, fontweight='bold', pad=10)
    ax2.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join("reports", "figures", "03_coefficient_stability_and_sparsity.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu biểu đồ thực nghiệm 3 vào: {fig_path}")

    logger.info("HOÀN THÀNH THỰC NGHIỆM 3 THÀNH CÔNG!\n")
    return df_benchmark

if __name__ == "__main__":
    run_experiment_3()
