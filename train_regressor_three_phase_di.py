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
    mae = np.atleast_1d(mean_absolute_error(y_true, y_pred, multioutput="raw_values"))
    rmse = np.atleast_1d(np.sqrt(mean_squared_error(y_true, y_pred, multioutput="raw_values")))
    r2 = np.atleast_1d(r2_score(y_true, y_pred, multioutput="raw_values"))

    print(f"\n{title}")
    for i, lab in enumerate(labels):
        r2_val = r2[i] if i < len(r2) else np.nan
        print(f"{lab:>10} | MAE={mae[i]:.5f}  RMSE={rmse[i]:.5f}  R²={r2_val:.5f}")

def renormalise_three_phase_predictions(y_pred):
    """
    Renormalise each predicted phase composition separately:
    phase 1 -> columns 0:3
    phase 2 -> columns 3:6
    phase 3 -> columns 6:9
    """
    y = np.asarray(y_pred, dtype=float).copy()
    y = np.clip(y, 0.0, None)

    y[:, 0:3] = y[:, 0:3] / np.clip(y[:, 0:3].sum(axis=1, keepdims=True), 1e-12, None)
    y[:, 3:6] = y[:, 3:6] / np.clip(y[:, 3:6].sum(axis=1, keepdims=True), 1e-12, None)
    y[:, 6:9] = y[:, 6:9] / np.clip(y[:, 6:9].sum(axis=1, keepdims=True), 1e-12, None)

    return y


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


def plot_by_system_triplet(meta_sub, y_true, y_pred):
    s1 = meta_sub["phase_1_system"].astype(str)
    s2 = meta_sub["phase_2_system"].astype(str)
    s3 = meta_sub["phase_3_system"].astype(str)

    triplets = s1 + " + " + s2 + " + " + s3

    labels = ["Cl1","Br1","I1","Cl2","Br2","I2","Cl3","Br3","I3"]

    for triplet in triplets.unique():
        mask = triplets == triplet
        yt = y_true[mask]
        yp = y_pred[mask]

        if len(yt) == 0:
            continue

        if len(yt) < 2:
            print(f"\nSystem triplet: {triplet}")
            print("Not enough samples for reliable per-triplet metrics.")
            continue

        print(f"\nSystem triplet: {triplet}")
        evaluate_regression(yt, yp, labels, f"{triplet} only")


def main():
    X, metadata = load_data()

    # Keep only three-phase di-halide samples
    mask = (
        (metadata["staged_label_level1"] == "three_phase") &
        (metadata["staged_label_level2"] == "di-halide")
    )

    X_sub = X[mask]
    meta_sub = metadata.loc[mask].reset_index(drop=True)

    target_cols = [
        "phase_1_comp_Cl", "phase_1_comp_Br", "phase_1_comp_I",
        "phase_2_comp_Cl", "phase_2_comp_Br", "phase_2_comp_I",
        "phase_3_comp_Cl", "phase_3_comp_Br", "phase_3_comp_I",
    ]

    y = meta_sub[target_cols].to_numpy(dtype=float)

    print("Loaded three-phase di-halide subset")
    print("X_sub shape:", X_sub.shape)
    print("y shape:", y.shape)

    print("\nPhase 1 systems:")
    print(meta_sub["phase_1_system"].value_counts())

    print("\nPhase 2 systems:")
    print(meta_sub["phase_2_system"].value_counts())

    print("\nPhase 3 systems:")
    print(meta_sub["phase_3_system"].value_counts())

    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X_sub,
        y,
        meta_sub,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    reg = RandomForestRegressor(
        n_estimators=400,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    reg.fit(X_train, y_train)

    joblib.dump(reg, "regressor_three_phase_di.pkl")
    print("Saved: regressor_three_phase_di.pkl")

    y_pred = reg.predict(X_test)

    labels = ["Cl1","Br1","I1","Cl2","Br2","I2","Cl3","Br3","I3"]

    evaluate_regression(y_test, y_pred, labels, "Raw predictions")

    y_pred_norm = renormalise_three_phase_predictions(y_pred)
    evaluate_regression(y_test, y_pred_norm, labels, "Renormalised predictions")

    plot_by_system_triplet(meta_test.reset_index(drop=True), y_test, y_pred_norm)
    plot_true_vs_pred(y_test, y_pred_norm, labels)


if __name__ == "__main__":
    main()