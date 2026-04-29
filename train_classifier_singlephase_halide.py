import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


DATA_DIR = "dataset_test"
PREFIX = "biox_test"
RANDOM_STATE = 42


def load_data(data_dir=DATA_DIR, prefix=PREFIX):
    X = np.load(f"{data_dir}/{prefix}_patterns.npy")
    metadata = pd.read_csv(f"{data_dir}/{prefix}_metadata.csv")
    return X, metadata


def plot_confusion(y_true, y_pred, title):
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.show()
    plt.close("all")


def main():
    X, metadata = load_data()

    # Keep only single-phase samples
    mask = metadata["staged_label_level1"] == "single_phase"
    X_single = X[mask]
    meta_single = metadata.loc[mask].reset_index(drop=True)

    # Target: mono-halide / di-halide / tri-halide
    y = meta_single["staged_label_level2"]

    print("Loaded single-phase subset")
    print("X_single shape:", X_single.shape)
    print("Metadata rows:", len(meta_single))
    print("\nClass counts:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X_single,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )

    clf.fit(X_train, y_train)

    import joblib
    joblib.dump(clf, "single_halide_classifier.pkl")
    print("Saved: single_halide_classifier.pkl")

    y_pred = clf.predict(X_test)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    plot_confusion(y_test, y_pred, "Single-phase halide classifier")

    # Optional: show a few prediction examples
    print("\nExample predictions:")
    for i in range(min(10, len(X_test))):
        print(f"true={y_test.iloc[i]:<12} pred={y_pred[i]:<12}")


if __name__ == "__main__":
    main()
