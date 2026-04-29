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


def evaluate_regression(y_true, y_pred, labels, title):
    mae = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(y_true, y_pred, multioutput="raw_values"))
    r2 = r2_score(y_true, y_pred, multioutput="raw_values")

    print(f"\n{title}")
    for i, lab in enumerate(labels):
        print(f"{lab:>10} | MAE={mae[i]:.5f}  RMSE={rmse[i]:.5f}  R²={r2[i]:.5f}")


def renormalise_three_phase(y_pred):
    y = np.asarray(y_pred, dtype=float).copy()
    y = np.clip(y, 0.0, None)

    # split phases
    p1 = y[:, 0:3]
    p2 = y[:, 3:6]
    p3 = y[:, 6:9]

    p1 /= np.clip(p1.sum(axis=1, keepdims=True), 1e-12, None)
    p2 /= np.clip(p2.sum(axis=1, keepdims=True), 1e-12, None)
    p3 /= np.clip(p3.sum(axis=1, keepdims=True), 1e-12, None)

    return np.concatenate([p1, p2, p3], axis=1)


def plot_true_vs_pred(y_true, y_pred, labels):
    for i, label in enumerate(labels):
        plt.figure(figsize=(5, 5))
        plt.scatter(y_true[:, i], y_pred[:, i], alpha=0.3)
        plt.plot([0, 1], [0, 1])
        plt.xlabel(f"True {label}")
        plt.ylabel(f"Predicted {label}")
        plt.title(label)
        plt.tight_layout()
        plt.show()
        plt.close("all")


def main():
    X, metadata = load_data()

    # FILTER: three-phase tri-halide
    mask = (
        (metadata["staged_label_level1"] == "three_phase") &
        (metadata["staged_label_level2"] == "tri-halide")
    )

    X_sub = X[mask]
    meta_sub = metadata.loc[mask].reset_index(drop=True)

    target_cols = [
        "phase_1_comp_Cl", "phase_1_comp_Br", "phase_1_comp_I",
        "phase_2_comp_Cl", "phase_2_comp_Br", "phase_2_comp_I",
        "phase_3_comp_Cl", "phase_3_comp_Br", "phase_3_comp_I",
    ]

    y = meta_sub[target_cols].to_numpy(dtype=float)

    print("Loaded three-phase tri-halide subset")
    print("X_sub shape:", X_sub.shape)
    print("y shape:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sub,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    reg = RandomForestRegressor(
        n_estimators=400,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    reg.fit(X_train, y_train)

    joblib.dump(reg, "regressor_three_phase_tri.pkl")
    print("Saved: regressor_three_phase_tri.pkl")

    y_pred = reg.predict(X_test)

    labels = [
        "Cl1","Br1","I1",
        "Cl2","Br2","I2",
        "Cl3","Br3","I3"
    ]

    evaluate_regression(y_test, y_pred, labels, "Raw predictions")

    y_pred_norm = renormalise_three_phase(y_pred)
    evaluate_regression(y_test, y_pred_norm, labels, "Renormalised predictions")

    plot_true_vs_pred(y_test, y_pred_norm, labels)


if __name__ == "__main__":
    main()