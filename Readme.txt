BiOX XRD CLASSIFIER AND COMPOSITION PREDICTOR
README.txt
==========

## OVERVIEW

This repository contains a Python pipeline for simulating, classifying, and predicting compositions of BiOX halide XRD patterns.

The system is designed for BiOCl, BiOBr, and BiOI-based systems, including:

* mono-halide
* di-halide
* tri-halide
* single-phase and multiphase mixtures (2-phase and 3-phase)

## PIPELINE STRUCTURE

The workflow is:

XRD pattern
↓
Phase classifier
↓
Halide classifier
↓
Class-specific regressor
↓
Predicted phase compositions

The classifiers determine:

* Phase count: single_phase, two_phase, three_phase
* Halide class: mono-halide, di-halide, tri-halide

The regressors predict composition:

* Cl, Br, I fractions per phase

---

## REQUIRED FILES

The following input files are required and must be placed in the project directory:

PDFCl.txt
PDFBr.txt
PDFI.txt
FWHMBin.txt

These are used by the pattern generator.

---

## INSTALLATION

Create a Python environment and install dependencies:

pip install numpy pandas matplotlib scikit-learn joblib

---

## STEP 1 — GENERATE DATASET

Run:

python generate_dataset.py

This will create:

dataset_test/biox_test_patterns.npy
dataset_test/biox_test_theta.npy
dataset_test/biox_test_metadata.csv

---

## STEP 2 — INSPECT DATASET

Run:

python inspect_dataset.py

This will:

* Plot random simulated patterns
* Show class distribution
* Allow visual validation of generated data

---

## STEP 3 — TRAIN CLASSIFIERS

Run:

python train_hierarchical_classifiers.py
python train_classifier_singlephase_halide.py
python train_classifier_multiphase_halide.py

This generates:

phase_classifier.pkl
phase23_classifier.pkl
single_halide_classifier.pkl
multi_halide_classifier.pkl

---

## STEP 4 — TRAIN REGRESSORS

Run:

python train_regressor_single_tri.py
python train_regressor_single_di.py
python train_regressor_two_phase_tri.py
python train_regressor_two_phase_di.py
python train_regressor_three_phase_tri.py
python train_regressor_three_phase_di.py

This generates:

regressor_single_tri.pkl
regressor_single_di.pkl
regressor_two_phase_tri.pkl
regressor_two_phase_di.pkl
regressor_three_phase_tri.pkl
regressor_three_phase_di.pkl

---

## STEP 5 — RUN UNIFIED INFERENCE

After training all models, run:

python unified_inference_pipeline.py

This will:

* Load all trained models
* Predict phase count
* Predict halide class
* Select correct regression branch
* Output predicted compositions

---

## IMPORTANT NOTES

* The "pattern" column in metadata CSV is empty by design

* Actual XRD patterns are stored in:

  biox_test_patterns.npy

* Metadata includes:

  * phase compositions
  * phase systems
  * weights
  * class labels

* Phases are ordered by descending weight:

  * phase_1 = dominant
  * phase_2 = secondary
  * phase_3 = tertiary

---

## FILES THAT MATTER

Core scripts:

biox_pattern_generator_v7.py
generate_dataset.py
inspect_dataset.py

train_hierarchical_classifiers.py
train_classifier_singlephase_halide.py
train_classifier_multiphase_halide.py

train_regressor_single_tri.py
train_regressor_single_di.py
train_regressor_two_phase_tri.py
train_regressor_two_phase_di.py
train_regressor_three_phase_tri.py
train_regressor_three_phase_di.py

unified_inference_pipeline.py

---

## RECOMMENDED .gitignore

**pycache**/
*.pkl
*.npy
dataset_test/
generated_*/

---

## CURRENT LIMITATIONS

* Only same-family multiphase systems are supported:

  * di + di
  * tri + tri

* Mixed systems (e.g. di + tri) are not included

* Mono-halide treated as classification-only (no regression)

* Phase weights are approximate and not fully reliable as quantitative outputs

---

## SCIENTIFIC INTERPRETATION

The model shows:

* Strong performance for dominant phases
* Degradation for secondary and tertiary phases
* Phase collapse when signals overlap
* Composition averaging in complex systems

These behaviours reflect:

* Physical limits of XRD
* Overlapping diffraction signals
* Limited separability of similar phases

---

## FINAL NOTE

This framework not only predicts phase composition, but also reveals when diffraction data is insufficient to uniquely resolve complex multiphase systems.
