from collections import Counter
from typing import Dict, Optional, Sequence

import numpy as np

from biox_pattern_generator_v7 import BiOXPatternSimulator, PhaseSpec


def composition_distance(c1, c2):
    c1 = np.array(c1, dtype=float)
    c2 = np.array(c2, dtype=float)
    return np.linalg.norm(c1 - c2)


def sample_pure_endmember(sim: BiOXPatternSimulator) -> PhaseSpec:
    endmember = str(sim.rng.choice(["Cl", "Br", "I"]))
    comp_map = {
        "Cl": (1.0, 0.0, 0.0),
        "Br": (0.0, 1.0, 0.0),
        "I": (0.0, 0.0, 1.0),
    }
    return PhaseSpec("pure", endmember, comp_map[endmember])


def sample_binary_phase(sim: BiOXPatternSimulator, min_component: float = 0.10) -> PhaseSpec:
    system = str(sim.rng.choice(["Cl-Br", "Cl-I", "Br-I"]))
    comp = sim._sample_binary_composition(system, min_component=min_component)
    return PhaseSpec("binary_ss", system, comp)


def sample_ternary_phase(sim: BiOXPatternSimulator, min_component: float = 0.10) -> PhaseSpec:
    comp = sim._sample_ternary_composition(min_component=min_component)
    return PhaseSpec("ternary_ss", "Cl-Br-I", comp)


def get_halide_class(phase_specs):
    kinds = {p.phase_kind for p in phase_specs}

    if kinds == {"pure"}:
        return "mono-halide"
    elif kinds == {"binary_ss"}:
        return "di-halide"
    elif kinds == {"ternary_ss"}:
        return "tri-halide"
    else:
        raise ValueError(
            f"Mixed halide systems detected: {kinds}. "
            "This dataset design should not generate mixed families."
        )


def sample_distinct_binary_specs(
    sim: BiOXPatternSimulator,
    n_phases: int,
    min_component: float = 0.10,
    min_distance: float = 0.10,
    max_attempts: int = 5000,
):
    chosen = []
    attempts = 0

    while len(chosen) < n_phases and attempts < max_attempts:
        candidate = sample_binary_phase(sim, min_component=min_component)

        if all(
            composition_distance(candidate.composition, prev.composition) >= min_distance
            for prev in chosen
        ):
            chosen.append(candidate)

        attempts += 1

    if len(chosen) < n_phases:
        raise RuntimeError("Could not sample sufficiently distinct binary phases.")

    return chosen


def sample_distinct_ternary_specs(
    sim: BiOXPatternSimulator,
    n_phases: int,
    min_component: float = 0.10,
    min_distance: float = 0.12,
    max_attempts: int = 5000,
):
    chosen = []
    attempts = 0

    while len(chosen) < n_phases and attempts < max_attempts:
        candidate = sample_ternary_phase(sim, min_component=min_component)

        if all(
            composition_distance(candidate.composition, prev.composition) >= min_distance
            for prev in chosen
        ):
            chosen.append(candidate)

        attempts += 1

    if len(chosen) < n_phases:
        raise RuntimeError("Could not sample sufficiently distinct ternary phases.")

    return chosen


def generate_family_constrained_dataset(
    sim: BiOXPatternSimulator,
    n_samples: int = 5000,
    class_probs: Optional[Dict[str, float]] = None,
    min_component: float = 0.10,
    min_phase_fraction: float = 0.10,
    min_distance_binary: float = 0.10,
    min_distance_ternary: float = 0.12,
    n_renderings_per_assembly: Sequence[int] = (1, 3),
    apply_background: bool = True,
    apply_noise: bool = True,
    final_normalise: bool = True,
):
    """
    Allowed:
      - pure endmembers
      - single binary solid solutions
      - single ternary/quaternary solid solutions
      - binary + binary
      - binary + binary + binary
      - ternary + ternary
      - ternary + ternary + ternary

    Forbidden:
      - pure + binary
      - pure + ternary
      - binary + ternary
    """
    if class_probs is None:
        class_probs = {
            "pure_endmember": 0.10,
            "single_binary_ss": 0.15,
            "single_ternary_ss": 0.20,
            "binary_multiphase_2": 0.20,
            "ternary_multiphase_2": 0.15,
            "binary_multiphase_3": 0.10,
            "ternary_multiphase_3": 0.10,
        }

    classes = list(class_probs.keys())
    probs = np.array(list(class_probs.values()), dtype=float)
    probs = probs / probs.sum()

    records = []
    sample_idx = 0
    max_total_attempts = 10 * n_samples
    total_attempts = 0

    while len(records) < n_samples and total_attempts < max_total_attempts:
        total_attempts += 1
        selected_class = str(sim.rng.choice(classes, p=probs))

        if selected_class == "pure_endmember":
            specs = [sample_pure_endmember(sim)]

        elif selected_class == "single_binary_ss":
            specs = [sample_binary_phase(sim, min_component=min_component)]

        elif selected_class == "single_ternary_ss":
            specs = [sample_ternary_phase(sim, min_component=min_component)]

        elif selected_class == "binary_multiphase_2":
            specs = sample_distinct_binary_specs(
                sim,
                n_phases=2,
                min_component=min_component,
                min_distance=min_distance_binary,
            )

        elif selected_class == "binary_multiphase_3":
            specs = sample_distinct_binary_specs(
                sim,
                n_phases=3,
                min_component=min_component,
                min_distance=min_distance_binary,
            )

        elif selected_class == "ternary_multiphase_2":
            specs = sample_distinct_ternary_specs(
                sim,
                n_phases=2,
                min_component=min_component,
                min_distance=min_distance_ternary,
            )

        elif selected_class == "ternary_multiphase_3":
            specs = sample_distinct_ternary_specs(
                sim,
                n_phases=3,
                min_component=min_component,
                min_distance=min_distance_ternary,
            )

        else:
            raise ValueError(f"Unknown class: {selected_class}")

        if len(specs) == 1:
            weights = [1.0]
        else:
            weights = sim.sample_phase_weights(len(specs), min_fraction=min_phase_fraction)

        # Sort phases by descending weight
        sorted_pairs = sorted(zip(weights, specs), key=lambda x: x[0], reverse=True)
        weights = [w for w, _ in sorted_pairs]
        specs = [s for _, s in sorted_pairs]

        halide_class = get_halide_class(specs)

        n_reps = int(
            sim.rng.integers(n_renderings_per_assembly[0], n_renderings_per_assembly[1] + 1)
        )

        for _ in range(n_reps):
            if len(records) >= n_samples:
                break

            rec = sim.generate_sample_from_specs(
                phase_specs=specs,
                phase_weights=weights,
                sample_id=f"{selected_class}_{sample_idx:06d}",
                min_phase_fraction=min_phase_fraction,
                apply_background=apply_background,
                apply_noise=apply_noise,
                final_normalise=final_normalise,
            )

            rec.staged_label_level2 = halide_class
            rec.class_label = f"{rec.staged_label_level1}__{halide_class}"

            records.append(rec)
            sample_idx += 1

    if len(records) < n_samples:
        raise RuntimeError(
            f"Stopped after {total_attempts} assembly attempts and generated "
            f"{len(records)} / {n_samples} samples. Relax the constraints or increase max attempts."
        )

    return records


if __name__ == "__main__":
    sim = BiOXPatternSimulator(data_dir=".", random_seed=42)

    records = generate_family_constrained_dataset(
        sim,
        n_samples=5000,
        min_component=0.10,
        min_phase_fraction=0.10,
        min_distance_binary=0.10,
        min_distance_ternary=0.12,
        n_renderings_per_assembly=(1, 3),
        apply_background=True,
        apply_noise=True,
        final_normalise=True,
    )

    sim.save_dataset(
        records,
        out_dir="dataset_test",
        prefix="biox_test",
    )

    counts = Counter(rec.class_label for rec in records)
    print("Dataset saved to ./dataset_test")
    print("Class-label counts:")
    for key, value in sorted(counts.items()):
        print(f"{key}: {value}")