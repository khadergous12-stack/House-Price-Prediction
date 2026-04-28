import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate(y_true, y_pred, df=None):
    # =========================
    # METRICS
    # =========================
    print("\n📊 MODEL PERFORMANCE")
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("MAE :", mean_absolute_error(y_true, y_pred))
    print("R2  :", r2_score(y_true, y_pred))

    sns.set(style="darkgrid", palette="coolwarm")

    # =========================
    # 1. HEATMAP (FIXED)
    # =========================
    if df is not None:
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            linewidths=0.5
        )
        plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig("images/heatmap.png")
        plt.close()

    # =========================
    # 2. ACTUAL vs PREDICTED
    # =========================
    sorted_idx = np.argsort(y_true)
    y_actual_sorted = np.array(y_true)[sorted_idx]
    y_pred_sorted = np.array(y_pred)[sorted_idx]

    plt.figure(figsize=(10, 6))
    plt.plot(y_actual_sorted, label="Actual Price", linewidth=2)
    plt.plot(y_pred_sorted, label="Predicted Price", linewidth=2)
    plt.title("Actual vs Predicted Prices", fontsize=14, fontweight="bold")
    plt.xlabel("Sorted Samples")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/prediction_clean.png")
    plt.close()

    # =========================
    # 3. SCATTER
    # =========================
    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.7)

    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted (Perfect Fit)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/prediction_scatter.png")
    plt.close()

    # =========================
    # 4. RESIDUAL
    # =========================
    residuals = np.array(y_true) - np.array(y_pred)

    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(y=0, color='red', linestyle='--', linewidth=2)

    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (Error)")
    plt.title("Residual Plot (Model Error Analysis)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/residual.png")
    plt.close()

    print("\n✅ Graphs saved in /images and /outputs folders")