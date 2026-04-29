import numpy as np
import joblib


def postprocess_prediction(raw_pred, n_phases):
    """
    Global postprocessing for composition-only regressors.

    - clip negatives
    - renormalise each phase composition separately so Cl+Br+I = 1
    """
    y = np.asarray(raw_pred, dtype=float).copy()
    y = np.clip(y, 0.0, None)

    if n_phases == 1:
        y[0:3] /= np.clip(y[0:3].sum(), 1e-12, None)

    elif n_phases == 2:
        y[0:3] /= np.clip(y[0:3].sum(), 1e-12, None)
        y[3:6] /= np.clip(y[3:6].sum(), 1e-12, None)

    elif n_phases == 3:
        y[0:3] /= np.clip(y[0:3].sum(), 1e-12, None)
        y[3:6] /= np.clip(y[3:6].sum(), 1e-12, None)
        y[6:9] /= np.clip(y[6:9].sum(), 1e-12, None)

    return y


def format_prediction_vector(pred, n_phases):
    """
    Convert flat prediction vector into structured dictionary.
    """
    if n_phases == 1:
        return {
            "phase_1": {
                "Cl": float(pred[0]),
                "Br": float(pred[1]),
                "I": float(pred[2]),
            }
        }

    elif n_phases == 2:
        return {
            "phase_1": {
                "Cl": float(pred[0]),
                "Br": float(pred[1]),
                "I": float(pred[2]),
            },
            "phase_2": {
                "Cl": float(pred[3]),
                "Br": float(pred[4]),
                "I": float(pred[5]),
            },
        }

    elif n_phases == 3:
        return {
            "phase_1": {
                "Cl": float(pred[0]),
                "Br": float(pred[1]),
                "I": float(pred[2]),
            },
            "phase_2": {
                "Cl": float(pred[3]),
                "Br": float(pred[4]),
                "I": float(pred[5]),
            },
            "phase_3": {
                "Cl": float(pred[6]),
                "Br": float(pred[7]),
                "I": float(pred[8]),
            },
        }

    return {"note": "Unsupported number of phases."}


def infer_pattern(
    pattern,
    phase_clf,
    phase23_clf,
    single_halide_clf,
    multi_halide_clf,
    reg_single_di,
    reg_single_tri,
    reg_two_di,
    reg_two_tri,
    reg_three_di,
    reg_three_tri,
):
    x = np.asarray(pattern).reshape(1, -1)

    # Step 1: single vs multiphase
    phase_gate = phase_clf.predict(x)[0]

    result = {
        "phase_gate": phase_gate,
        "phase_count_label": None,
        "halide_label": None,
        "regression_branch": None,
        "prediction": None,
    }

    # -------------------------
    # SINGLE PHASE branch
    # -------------------------
    if phase_gate == "single_phase":
        result["phase_count_label"] = "single_phase"

        halide_pred = single_halide_clf.predict(x)[0]
        result["halide_label"] = halide_pred

        if halide_pred == "mono-halide":
            result["regression_branch"] = "mono_halide_terminal"
            result["prediction"] = {
                "note": (
                    "Mono-halide detected. No regressor is used here. "
                    "Add a dedicated BiOCl/BiOBr/BiOI classifier if you want exact endmember identification."
                )
            }

        elif halide_pred == "di-halide":
            raw = reg_single_di.predict(x)[0]
            pred = postprocess_prediction(raw, n_phases=1)
            result["regression_branch"] = "single_phase_di_halide"
            result["prediction"] = format_prediction_vector(pred, n_phases=1)

        elif halide_pred == "tri-halide":
            raw = reg_single_tri.predict(x)[0]
            pred = postprocess_prediction(raw, n_phases=1)
            result["regression_branch"] = "single_phase_tri_halide"
            result["prediction"] = format_prediction_vector(pred, n_phases=1)

        return result

    # -------------------------
    # MULTIPHASE branch
    # -------------------------
    result["phase_count_label"] = phase23_clf.predict(x)[0]

    halide_pred = multi_halide_clf.predict(x)[0]
    result["halide_label"] = halide_pred

    if result["phase_count_label"] == "two_phase" and halide_pred == "di-halide":
        raw = reg_two_di.predict(x)[0]
        pred = postprocess_prediction(raw, n_phases=2)
        result["regression_branch"] = "two_phase_di_halide"
        result["prediction"] = format_prediction_vector(pred, n_phases=2)

    elif result["phase_count_label"] == "two_phase" and halide_pred == "tri-halide":
        raw = reg_two_tri.predict(x)[0]
        pred = postprocess_prediction(raw, n_phases=2)
        result["regression_branch"] = "two_phase_tri_halide"
        result["prediction"] = format_prediction_vector(pred, n_phases=2)

    elif result["phase_count_label"] == "three_phase" and halide_pred == "di-halide":
        raw = reg_three_di.predict(x)[0]
        pred = postprocess_prediction(raw, n_phases=3)
        result["regression_branch"] = "three_phase_di_halide"
        result["prediction"] = format_prediction_vector(pred, n_phases=3)

    elif result["phase_count_label"] == "three_phase" and halide_pred == "tri-halide":
        raw = reg_three_tri.predict(x)[0]
        pred = postprocess_prediction(raw, n_phases=3)
        result["regression_branch"] = "three_phase_tri_halide"
        result["prediction"] = format_prediction_vector(pred, n_phases=3)

    else:
        result["regression_branch"] = "not_implemented"
        result["prediction"] = {
            "note": (
                f"No branch implemented for phase_count={result['phase_count_label']} "
                f"and halide_label={halide_pred}"
            )
        }

    return result


def load_models():
    models = {
        "phase_clf": joblib.load("phase_classifier.pkl"),
        "phase23_clf": joblib.load("phase23_classifier.pkl"),
        "single_halide_clf": joblib.load("single_halide_classifier.pkl"),
        "multi_halide_clf": joblib.load("multi_halide_classifier.pkl"),
        "reg_single_di": joblib.load("regressor_single_di.pkl"),
        "reg_single_tri": joblib.load("regressor_single_tri.pkl"),
        "reg_two_di": joblib.load("regressor_two_phase_di.pkl"),
        "reg_two_tri": joblib.load("regressor_two_phase_tri.pkl"),
        "reg_three_di": joblib.load("regressor_three_phase_di.pkl"),
        "reg_three_tri": joblib.load("regressor_three_phase_tri.pkl"),
    }
    return models

import pandas as pd

metadata = pd.read_csv("dataset_test/biox_test_metadata.csv")
print(metadata.iloc[2097])
def main():
    models = load_models()

    # Example test on one simulated pattern
    patterns = np.load("dataset_test/biox_test_patterns.npy")
    pattern = patterns[2097]

    result = infer_pattern(
        pattern=pattern,
        phase_clf=models["phase_clf"],
        phase23_clf=models["phase23_clf"],
        single_halide_clf=models["single_halide_clf"],
        multi_halide_clf=models["multi_halide_clf"],
        reg_single_di=models["reg_single_di"],
        reg_single_tri=models["reg_single_tri"],
        reg_two_di=models["reg_two_di"],
        reg_two_tri=models["reg_two_tri"],
        reg_three_di=models["reg_three_di"],
        reg_three_tri=models["reg_three_tri"],
    )

    print("Unified inference result:")
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()