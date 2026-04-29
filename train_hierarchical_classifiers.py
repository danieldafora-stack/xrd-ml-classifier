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


def classifier_1_single_vs_multi(X, metadata):
    y = metadata["staged_label_level1"].copy()
    y = y.replace(
        {
            "single_phase": "single_phase",
            "two_phase": "multiphase",
            "three_phase": "multiphase",
        }
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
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
    joblib.dump(clf, "phase_classifier.pkl")
    print("Saved: phase_classifier.pkl")

    y_pred = clf.predict(X_test)

    print("\n" + "=" * 80)
    print("CLASSIFIER 1: single_phase vs multiphase")
    print("=" * 80)
    print("\nClass counts:")
    print(y.value_counts())
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))
    plot_confusion(y_test, y_pred, "Classifier 1: single_phase vs multiphase")

    return clf


def classifier_2_two_vs_three(X, metadata):
    mask = metadata["staged_label_level1"].isin(["two_phase", "three_phase"])
    X_sub = X[mask]
    y_sub = metadata.loc[mask, "staged_label_level1"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_sub,
        y_sub,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_sub,
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)
    import joblib
    joblib.dump(clf, "phase23_classifier.pkl")
    y_pred = clf.predict(X_test)

    print("\n" + "=" * 80)
    print("CLASSIFIER 2: two_phase vs three_phase")
    print("=" * 80)
    print("\nClass counts:")
    print(y_sub.value_counts())
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))
    plot_confusion(y_test, y_pred, "Classifier 2: two_phase vs three_phase")

    return clf


def hierarchical_predict(clf1, clf2, X):
    """
    Hierarchical inference:
      1) Classifier 1 predicts single_phase vs multiphase
      2) If multiphase, Classifier 2 predicts two_phase vs three_phase
    """
    pred1 = clf1.predict(X)
    final_pred = []

    for i, p1 in enumerate(pred1):
        if p1 == "single_phase":
            final_pred.append("single_phase")
        else:
            p2 = clf2.predict(X[i].reshape(1, -1))[0]
            final_pred.append(p2)

    return np.array(final_pred)


def evaluate_hierarchical_pipeline(X, metadata, test_size=0.20):
    """
    Cleaner end-to-end evaluation:
    one shared split, then:
      - train clf1 on train
      - train clf2 only on train multiphase
      - evaluate final hierarchical predictions on test
    """
    y_full = metadata["staged_label_level1"].copy()

    idx_all = np.arange(len(X))
    idx_train, idx_test = train_test_split(
        idx_all,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y_full,
    )

    X_train = X[idx_train]
    X_test = X[idx_test]
    y_train = y_full.iloc[idx_train].reset_index(drop=True)
    y_test = y_full.iloc[idx_test].reset_index(drop=True)

    # Classifier 1 labels
    y1_train = y_train.replace(
        {
            "single_phase": "single_phase",
            "two_phase": "multiphase",
            "three_phase": "multiphase",
        }
    )

    clf1 = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf1.fit(X_train, y1_train)

    # Classifier 2 on training multiphase only
    train_multi_mask = y_train.isin(["two_phase", "three_phase"])
    X2_train = X_train[train_multi_mask]
    y2_train = y_train[train_multi_mask]

    clf2 = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf2.fit(X2_train, y2_train)

    # Hierarchical prediction on test
    y_pred = hierarchical_predict(clf1, clf2, X_test)

    print("\n" + "=" * 80)
    print("HIERARCHICAL PIPELINE: final 3-class result")
    print("=" * 80)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))
    plot_confusion(y_test, y_pred, "Hierarchical pipeline: final 3-class result")

    return clf1, clf2


if __name__ == "__main__":
    X, metadata = load_data()

    print("Loaded dataset")
    print("X shape:", X.shape)
    print("Metadata rows:", len(metadata))
    print("\nFull class counts:")
    print(metadata["staged_label_level1"].value_counts())

    # Inspect each classifier separately
    _ = classifier_1_single_vs_multi(X, metadata)
    _ = classifier_2_two_vs_three(X, metadata)

    # End-to-end hierarchical evaluation
    clf1, clf2 = evaluate_hierarchical_pipeline(X, metadata)

