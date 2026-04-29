import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_DIR = "dataset_test"
PREFIX = "biox_test"
RANDOM_STATE = 42


def load_data(data_dir=DATA_DIR, prefix=PREFIX):
    X = np.load(f"{data_dir}/{prefix}_patterns.npy")
    metadata = pd.read_csv(f"{data_dir}/{prefix}_metadata.csv")
    return X, metadata


def evaluate_regression(y_true, y_pred, title):
    mae = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(y_true, y_pred, multioutput="raw_values"))
    r2 = r2_score(y_true, y_pred, multioutput="raw_values")

    print(f"\n{title}")
    print("MAE  [Cl, Br, I]:", mae)
    print("RMSE [Cl, Br, I]:", rmse)
    print("R²   [Cl, Br, I]:", r2)


def plot_true_vs_pred(y_true, y_pred):
    labels = ["Cl", "Br", "I"]

    for i, label in enumerate(labels):
        plt.figure(figsize=(5, 5))
        plt.scatter(y_true[:, i], y_pred[:, i], alpha=0.5)
        plt.plot([0, 1], [0, 1])
        plt.xlabel(f"True {label}")
        plt.ylabel(f"Predicted {label}")
        plt.title(f"{label}: true vs predicted")
        plt.tight_layout()
        plt.show()
        plt.close("all")


def plot_by_system(meta_sub, y_true, y_pred):
    systems = meta_sub["phase_1_system"].unique()

    for system in systems:
        mask = meta_sub["phase_1_system"] == system
        yt = y_true[mask]
        yp = y_pred[mask]

        if len(yt) == 0:
            continue

        print(f"\nSystem: {system}")
        evaluate_regression(yt, yp, f"{system} only")


def main():
    X, metadata = load_data()

    # Keep only single-phase di-halide samples
    mask = (
        (metadata["staged_label_level1"] == "single_phase") &
        (metadata["staged_label_level2"] == "di-halide")
    )

    X_sub = X[mask]
    meta_sub = metadata.loc[mask].reset_index(drop=True)

    # Target = dominant phase composition
    # For di-halide, one of these should be zero
    y = meta_sub[
        ["phase_1_comp_Cl", "phase_1_comp_Br", "phase_1_comp_I"]
    ].to_numpy(dtype=float)

    print("Loaded single-phase di-halide subset")
    print("X_sub shape:", X_sub.shape)
    print("y shape:", y.shape)
    print("\nSystems:")
    print(meta_sub["phase_1_system"].value_counts())

    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X_sub,
        y,
        meta_sub,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    reg = RandomForestRegressor(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    reg.fit(X_train, y_train)

    joblib.dump(reg, "regressor_single_di.pkl")
    print("Saved: regressor_single_di.pkl")

    y_pred = reg.predict(X_test)

    evaluate_regression(y_test, y_pred, "Raw predictions")

    # Optional renormalisation
    row_sums = y_pred.sum(axis=1, keepdims=True)
    y_pred_norm = y_pred / np.clip(row_sums, 1e-12, None)

    evaluate_regression(y_test, y_pred_norm, "Renormalised predictions")

    # How good is it per binary system?
    plot_by_system(meta_test, y_test, y_pred_norm)

    plot_true_vs_pred(y_test, y_pred_norm)


if __name__ == "__main__":
    main()