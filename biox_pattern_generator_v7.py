from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import json
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PhaseSpec:
    """Description of one phase in a simulated sample."""
    phase_kind: str  # pure | binary_ss | ternary_ss
    system: str      # Cl | Br | I | Cl-Br | Cl-I | Br-I | Cl-Br-I
    composition: Tuple[float, float, float]  # (Cl, Br, I)


@dataclass
class SampleRecord:
    sample_id: str
    n_phases: int
    phase_specs: List[PhaseSpec]
    phase_weights: List[float]
    is_single_phase: bool
    has_solid_solution: bool
    has_binary_ss: bool
    has_ternary_ss: bool
    staged_label_level1: str
    staged_label_level2: str
    phase_signature: str
    class_label: str
    pattern: np.ndarray

    def to_metadata(self) -> Dict:
        d = asdict(self)
        d["pattern"] = None
        return d


class BiOXPatternSimulator:
    """
    Python reimplementation and upgrade of the MATLAB BiOX simulator.

    Main features:
    1) true multiphase mixtures
    2) proper ternary interpolation from all three endmembers
    3) background + Poisson/Gaussian noise
    4) instrument variability and class-aware broadening
    5) staged labels for hierarchical classification
    6) controlled sampling policy for realistic ML datasets
    """

    ENDMEMBER_NAMES = ("Cl", "Br", "I")

    def __init__(
        self,
        data_dir: str | Path,
        theta_min: float = 5.0158,
        theta_max: float = 69.9758,
        theta_step: float = 0.032,
        mix_range_normalise: bool = False,
        apply_background: bool = True,
        apply_noise: bool = True,
        final_normalise: bool = True,
        random_seed: Optional[int] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.theta = np.arange(theta_min, theta_max + 0.5 * theta_step, theta_step)
        self.mix_range_normalise = mix_range_normalise
        self.apply_background = apply_background
        self.apply_noise = apply_noise
        self.final_normalise = final_normalise
        self.rng = np.random.default_rng(random_seed)
        self.endmembers = self.load_endmembers()
        self._reflection_table_cache: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Loading and reflection alignment
    # ------------------------------------------------------------------
    def _resolve_existing_path(self, basename: str) -> Path:
        candidates = [
            self.data_dir / basename,
            self.data_dir / f"{basename}.txt",
            self.data_dir / f"{basename}.dat",
            self.data_dir / f"{basename}.csv",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not find {basename} in {self.data_dir}")

    @staticmethod
    def _read_numeric_matrix(path: Path) -> np.ndarray:
        try:
            arr = np.loadtxt(path)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr.astype(float)
        except Exception:
            pass

        df = pd.read_csv(
            path,
            sep=r"[\s,;\t]+",
            engine="python",
            header=None,
            comment="#",
            skip_blank_lines=True,
        )
        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if df.empty:
            raise ValueError(f"No numeric data found in {path}")
        arr = df.to_numpy(dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def load_endmembers(self) -> Dict[str, pd.DataFrame]:
        file_map = {
            "Cl": self._resolve_existing_path("PDFCl"),
            "Br": self._resolve_existing_path("PDFBr") if any((self.data_dir / x).exists() for x in ["PDFBr", "PDFBr.txt", "PDFBr.csv", "PDFBr.dat"]) else self._resolve_existing_path("PDFBr2"),
            "I": self._resolve_existing_path("PDFI"),
        }
        fwhm_path = self._resolve_existing_path("FWHMBin")

        fwhm = self._read_numeric_matrix(fwhm_path)
        if fwhm.ndim == 1:
            fwhm = fwhm.reshape(-1, 1)
        if fwhm.shape[1] < 3:
            raise ValueError(f"FWHMBin should have 3 columns (Cl, Br, I). Found shape {fwhm.shape}.")

        tables: Dict[str, pd.DataFrame] = {}
        for idx, (name, path) in enumerate(file_map.items()):
            arr = self._read_numeric_matrix(path)
            if arr.ndim != 2 or arr.shape[1] < 6:
                raise ValueError(
                    f"Unexpected shape for {path.name}: {arr.shape}. "
                    "Expected 6 or 7 numeric columns. Supported layouts are: "
                    "[h, k, l, d, 2theta, intensity] or [index, h, k, l, d, 2theta, intensity]."
                )

            # Support both:
            #   6-column layout: [h, k, l, d, 2theta, intensity]
            #   7-column layout: [index, h, k, l, d, 2theta, intensity]
            if arr.shape[1] >= 7:
                h = arr[:, 1].astype(int)
                k = arr[:, 2].astype(int)
                l = arr[:, 3].astype(int)
                d = arr[:, 4].astype(float)
                two_theta = arr[:, 5].astype(float)
                intensity = arr[:, 6].astype(float) / 100.0
            else:
                h = arr[:, 0].astype(int)
                k = arr[:, 1].astype(int)
                l = arr[:, 2].astype(int)
                d = arr[:, 3].astype(float)
                two_theta = arr[:, 4].astype(float)
                intensity = arr[:, 5].astype(float) / 100.0

            df = pd.DataFrame(
                {
                    "h": h,
                    "k": k,
                    "l": l,
                    "d": d,
                    "two_theta": two_theta,
                    "intensity": intensity,
                }
            )
            df = df.loc[df["two_theta"] < self.theta[-1]].copy().reset_index(drop=True)

            fwhm_col = fwhm[:, idx].astype(float)
            if len(fwhm_col) == len(df):
                df["fwhm"] = fwhm_col
            else:
                src_idx = np.linspace(0.0, 1.0, num=len(fwhm_col))
                dst_idx = np.linspace(0.0, 1.0, num=len(df))
                df["fwhm"] = np.interp(dst_idx, src_idx, fwhm_col)

            df["endmember"] = name
            df["hkl"] = list(zip(df["h"], df["k"], df["l"]))
            tables[name] = df

        return tables

    def reflection_table(self) -> pd.DataFrame:
        if self._reflection_table_cache is not None:
            return self._reflection_table_cache.copy()

        merged: Optional[pd.DataFrame] = None
        for name in self.ENDMEMBER_NAMES:
            df = self.endmembers[name][["hkl", "two_theta", "intensity", "fwhm"]].copy()
            df = df.rename(
                columns={
                    "two_theta": f"two_theta_{name}",
                    "intensity": f"intensity_{name}",
                    "fwhm": f"fwhm_{name}",
                }
            )
            if merged is None:
                merged = df
            else:
                merged = merged.merge(df, on="hkl", how="outer")

        assert merged is not None
        self._reflection_table_cache = merged.sort_values(by="hkl").reset_index(drop=True)
        return self._reflection_table_cache.copy()

    # ------------------------------------------------------------------
    # Peak profiles and phase generation
    # ------------------------------------------------------------------
    @staticmethod
    def pseudo_voigt(x: np.ndarray, center: float, intensity: float, fwhm: float, eta: float) -> np.ndarray:
        sigma = max(1e-8, fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0))))
        gamma = max(1e-8, fwhm / 2.0)
        gaussian = intensity * np.exp(-((x - center) ** 2) / (2.0 * sigma**2))
        lorentz = intensity / (1.0 + ((x - center) / gamma) ** 2)
        return eta * lorentz + (1.0 - eta) * gaussian

    @staticmethod
    def _safe_weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
        """
        Weighted average that respects the requested composition.

        Important:
        - Only endmembers with finite values are eligible.
        - If none of the eligible endmembers has positive composition weight,
          return NaN instead of falling back to equal weights.
        This prevents foreign reflections from leaking into pure phases or
        partially weighted solid solutions.
        """
        mask = np.isfinite(values)
        if not np.any(mask):
            return math.nan
        v = values[mask]
        w = weights[mask]
        if np.sum(w) <= 0:
            return math.nan
        return float(np.average(v, weights=w))

    def generate_phase_pattern(
        self,
        composition: Sequence[float],
        instrument: Optional[Dict[str, float]] = None,
        per_peak_fwhm_sigma: float = 0.03,
        per_peak_intensity_sigma: float = 0.05,
    ) -> np.ndarray:
        comp = np.array(composition, dtype=float)
        if comp.shape != (3,):
            raise ValueError("Composition must be length 3: (Cl, Br, I)")
        if np.any(comp < 0):
            raise ValueError(f"Negative composition encountered: {comp}")
        total = np.sum(comp)
        if total <= 0:
            raise ValueError("Composition sum must be > 0")
        comp = comp / total

        instrument = instrument or {}
        zero_shift = instrument.get("zero_shift", 0.0)
        width_scale = instrument.get("width_scale", 1.0)
        eta = instrument.get("eta", 0.5)

        table = self.reflection_table()
        weights = np.array([comp[0], comp[1], comp[2]], dtype=float)
        out = np.zeros_like(self.theta, dtype=float)

        # Skip reflections that are absent from all endmembers that actually
        # contribute to the requested composition.
        active = weights > 0

        for _, row in table.iterrows():
            positions = np.array(
                [row.get("two_theta_Cl", np.nan), row.get("two_theta_Br", np.nan), row.get("two_theta_I", np.nan)],
                dtype=float,
            )
            intensities = np.array(
                [row.get("intensity_Cl", np.nan), row.get("intensity_Br", np.nan), row.get("intensity_I", np.nan)],
                dtype=float,
            )
            widths = np.array(
                [row.get("fwhm_Cl", np.nan), row.get("fwhm_Br", np.nan), row.get("fwhm_I", np.nan)],
                dtype=float,
            )

            if not np.any(np.isfinite(positions[active])):
                continue

            center = self._safe_weighted_average(positions, weights)
            intensity = self._safe_weighted_average(intensities, weights)
            fwhm = self._safe_weighted_average(widths, weights)

            if not np.isfinite(center) or not np.isfinite(intensity) or not np.isfinite(fwhm):
                continue
            if center < self.theta[0] or center > self.theta[-1]:
                continue

            jittered_center = center + zero_shift + self.rng.normal(0.0, 0.003)

            fwhm_factor = 1.0 + self.rng.normal(0.0, per_peak_fwhm_sigma)
            jittered_fwhm = max(1e-4, fwhm * width_scale * fwhm_factor)

            intensity_factor = 1.0 + self.rng.normal(0.0, per_peak_intensity_sigma)
            jittered_intensity = max(0.0, intensity * intensity_factor)

            out += self.pseudo_voigt(self.theta, jittered_center, jittered_intensity, jittered_fwhm, eta)

        if self.mix_range_normalise and np.max(out) > 0:
            out = (out - np.min(out)) / (np.max(out) - np.min(out) + 1e-12)
        return out

    def sample_instrument(self) -> Dict[str, float]:
        return {
            "zero_shift": float(self.rng.normal(0.0, 0.015)),
            "eta": float(np.clip(self.rng.normal(0.5, 0.08), 0.2, 0.8)),
        }

    def sample_width_profile(self, phase_specs: Sequence[PhaseSpec]) -> Dict[str, float]:
        """
        Class-aware broadening profile based on your experimental observation:
        - pure endmembers: narrow
        - single-phase solid solutions: slightly broader
        - multiphase samples: broader still
        All remain anchored to the experimental FWHMBin envelope.
        """
        n_phases = len(phase_specs)
        has_ss = any(p.phase_kind != "pure" for p in phase_specs)

        if n_phases == 1 and not has_ss:
            return {
                "global_width_scale": float(self.rng.uniform(0.92, 1.02)),
                "per_peak_fwhm_sigma": 0.02,
                "per_peak_intensity_sigma": 0.05,
            }
        if n_phases == 1 and has_ss:
            return {
                "global_width_scale": float(self.rng.uniform(0.98, 1.08)),
                "per_peak_fwhm_sigma": 0.04,
                "per_peak_intensity_sigma": 0.06,
            }
        if n_phases == 2:
            return {
                "global_width_scale": float(self.rng.uniform(1.03, 1.15)),
                "per_peak_fwhm_sigma": 0.05,
                "per_peak_intensity_sigma": 0.08,
            }
        return {
            "global_width_scale": float(self.rng.uniform(1.08, 1.22)),
            "per_peak_fwhm_sigma": 0.07,
            "per_peak_intensity_sigma": 0.10,
        }

    # ------------------------------------------------------------------
    # Phase identification and library utilities
    # ------------------------------------------------------------------
    @staticmethod
    def identify_phase_spec(composition: Sequence[float], tol: float = 1e-8) -> PhaseSpec:
        comp = np.array(composition, dtype=float)
        comp[np.abs(comp) < tol] = 0.0
        nz = np.where(comp > 0)[0]
        names = np.array(["Cl", "Br", "I"])

        if len(nz) == 1:
            return PhaseSpec("pure", names[nz[0]], tuple(comp.tolist()))
        if len(nz) == 2:
            system = f"{names[nz[0]]}-{names[nz[1]]}"
            return PhaseSpec("binary_ss", system, tuple(comp.tolist()))
        if len(nz) == 3:
            return PhaseSpec("ternary_ss", "Cl-Br-I", tuple(comp.tolist()))
        raise ValueError(f"Invalid phase composition: {composition}")

    def edge_grid(self, start: float = 0.1, stop: float = 0.8, step: float = 0.031) -> List[Tuple[float, float, float]]:
        xs = np.arange(start, stop + 0.5 * step, step)
        phases: List[Tuple[float, float, float]] = []
        for x in xs:
            phases.extend(
                [
                    (float(x), float(1 - x), 0.0),
                    (float(x), 0.0, float(1 - x)),
                    (0.0, float(x), float(1 - x)),
                ]
            )
        return phases

    def simplex_grid(self, start: float = 0.1, stop: float = 0.8, step: float = 0.031) -> List[Tuple[float, float, float]]:
        xs = np.arange(start, stop + 0.5 * step, step)
        phases: List[Tuple[float, float, float]] = []
        for a in xs:
            for b in xs:
                c = 1.0 - a - b
                if c > 0:
                    phases.append((float(a), float(b), float(c)))
        return phases

    def single_phase_library(self, start: float = 0.1, stop: float = 0.8, step: float = 0.031) -> List[PhaseSpec]:
        library = [
            PhaseSpec("pure", "Cl", (1.0, 0.0, 0.0)),
            PhaseSpec("pure", "Br", (0.0, 1.0, 0.0)),
            PhaseSpec("pure", "I", (0.0, 0.0, 1.0)),
        ]
        seen = {tuple(round(x, 10) for x in p.composition) for p in library}
        for comp in self.edge_grid(start=start, stop=stop, step=step):
            rounded = tuple(round(x, 10) for x in comp)
            if rounded not in seen:
                library.append(self.identify_phase_spec(comp))
                seen.add(rounded)
        for comp in self.simplex_grid(start=start, stop=stop, step=step):
            rounded = tuple(round(x, 10) for x in comp)
            if rounded not in seen:
                library.append(self.identify_phase_spec(comp))
                seen.add(rounded)
        return library

    # ------------------------------------------------------------------
    # Composition and mixture-weight sampling
    # ------------------------------------------------------------------
    def _sample_binary_composition(self, system: str, min_component: float = 0.10) -> Tuple[float, float, float]:
        low = min_component
        high = 1.0 - min_component
        x = float(self.rng.uniform(low, high))
        if system == "Cl-Br":
            return (x, 1.0 - x, 0.0)
        if system == "Cl-I":
            return (x, 0.0, 1.0 - x)
        if system == "Br-I":
            return (0.0, x, 1.0 - x)
        raise ValueError(f"Unknown binary system: {system}")

    def _sample_ternary_composition(self, min_component: float = 0.10) -> Tuple[float, float, float]:
        if min_component >= 1.0 / 3.0:
            raise ValueError("min_component for ternary must be < 1/3.")
        for _ in range(10000):
            comp = self.rng.dirichlet([1.2, 1.2, 1.2])
            if np.min(comp) >= min_component:
                return tuple(float(x) for x in comp)
        raise RuntimeError("Failed to sample ternary composition with requested minimum component.")

    def sample_random_phase_spec(
        self,
        p_phase_kind: Sequence[float] = (0.15, 0.40, 0.45),
        min_component: float = 0.10,
    ) -> PhaseSpec:
        kinds = np.array(["pure", "binary_ss", "ternary_ss"])
        probs = np.array(p_phase_kind, dtype=float)
        probs = probs / probs.sum()
        kind = str(self.rng.choice(kinds, p=probs))

        if kind == "pure":
            endmember = str(self.rng.choice(np.array(["Cl", "Br", "I"])))
            comp_map = {
                "Cl": (1.0, 0.0, 0.0),
                "Br": (0.0, 1.0, 0.0),
                "I": (0.0, 0.0, 1.0),
            }
            return PhaseSpec("pure", endmember, comp_map[endmember])

        if kind == "binary_ss":
            system = str(self.rng.choice(np.array(["Cl-Br", "Cl-I", "Br-I"])))
            return PhaseSpec("binary_ss", system, self._sample_binary_composition(system, min_component=min_component))

        return PhaseSpec("ternary_ss", "Cl-Br-I", self._sample_ternary_composition(min_component=min_component))

    def sample_phase_weights(self, n_phases: int, min_fraction: float = 0.10) -> List[float]:
        if n_phases < 1:
            raise ValueError("n_phases must be >= 1")
        if n_phases == 1:
            return [1.0]
        if min_fraction * n_phases >= 1.0:
            raise ValueError("min_fraction too high for the requested number of phases.")

        slack = 1.0 - n_phases * min_fraction
        base = self.rng.dirichlet(np.ones(n_phases))
        weights = min_fraction + slack * base
        weights = weights / np.sum(weights)
        return [float(x) for x in weights]

    # ------------------------------------------------------------------
    # Mixtures, background, and noise
    # ------------------------------------------------------------------
    def mix_phase_patterns(self, phase_patterns: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
        weights = np.array(weights, dtype=float)
        weights = weights / np.sum(weights)
        out = np.zeros_like(self.theta, dtype=float)
        for w, patt in zip(weights, phase_patterns):
            out += w * np.asarray(patt, dtype=float)
        return out

    def render_pattern(
        self,
        pattern: np.ndarray,
        apply_background: Optional[bool] = None,
        apply_noise: Optional[bool] = None,
        final_normalise: Optional[bool] = None,
        poisson_scale_range: Tuple[float, float] = (800.0, 5000.0),
        gaussian_sigma_range: Tuple[float, float] = (0.0005, 0.004),
        background_strength_range: Tuple[float, float] = (0.002, 0.025),
    ) -> np.ndarray:
        y = np.asarray(pattern, dtype=float).copy()

        if apply_background is None:
            apply_background = self.apply_background
        if apply_noise is None:
            apply_noise = self.apply_noise
        if final_normalise is None:
            final_normalise = self.final_normalise

        if apply_background:
            bg_strength = self.rng.uniform(*background_strength_range)
            decay = self.rng.uniform(0.02, 0.08)
            offset = self.rng.uniform(0.0, bg_strength * 0.15)
            ripple_amp = self.rng.uniform(0.0, bg_strength * 0.03)
            ripple_freq = self.rng.uniform(0.08, 0.18)
            background = (
                offset
                + bg_strength * np.exp(-decay * (self.theta - self.theta[0]))
                + 0.08 * bg_strength * ((self.theta - np.mean(self.theta)) / (self.theta[-1] - self.theta[0])) ** 2
                + ripple_amp * np.sin(ripple_freq * self.theta + self.rng.uniform(0, 2 * np.pi))
            )
            y = np.clip(y + background, 0.0, None)

        if apply_noise:
            poisson_scale = self.rng.uniform(*poisson_scale_range)
            counts = np.clip(np.round(y * poisson_scale), 0, None).astype(int)
            y = self.rng.poisson(counts) / poisson_scale
            gaussian_sigma = self.rng.uniform(*gaussian_sigma_range)
            y += self.rng.normal(0.0, gaussian_sigma, size=y.shape)
            y = np.clip(y, 0.0, None)

        if final_normalise and np.max(y) > 0:
            y = y / np.max(y)
        return y

    def add_background_and_noise(
        self,
        pattern: np.ndarray,
        poisson_scale_range: Tuple[float, float] = (800.0, 5000.0),
        gaussian_sigma_range: Tuple[float, float] = (0.0005, 0.004),
        background_strength_range: Tuple[float, float] = (0.002, 0.025),
    ) -> np.ndarray:
        return self.render_pattern(
            pattern,
            poisson_scale_range=poisson_scale_range,
            gaussian_sigma_range=gaussian_sigma_range,
            background_strength_range=background_strength_range,
        )

    def debug_phase_pattern(
        self,
        composition: Sequence[float],
        instrument: Optional[Dict[str, float]] = None,
        per_peak_fwhm_sigma: float = 0.03,
        per_peak_intensity_sigma: float = 0.05,
        apply_background: bool = False,
        apply_noise: bool = False,
        final_normalise: bool = False,
    ) -> np.ndarray:
        base = self.generate_phase_pattern(
            composition,
            instrument=instrument,
            per_peak_fwhm_sigma=per_peak_fwhm_sigma,
            per_peak_intensity_sigma=per_peak_intensity_sigma,
        )
        return self.render_pattern(
            base,
            apply_background=apply_background,
            apply_noise=apply_noise,
            final_normalise=final_normalise,
        )

    # ------------------------------------------------------------------
    # Labels and metadata
    # ------------------------------------------------------------------
    def staged_labels_for_sample(self, phase_specs: Sequence[PhaseSpec]) -> Tuple[str, str, str, str]:
        n = len(phase_specs)
        if n == 1:
            level1 = "single_phase"
        elif n == 2:
            level1 = "two_phase"
        elif n == 3:
            level1 = "three_phase"
        else:
            level1 = f"{n}_phase"

        has_binary_ss = any(p.phase_kind == "binary_ss" for p in phase_specs)
        has_ternary_ss = any(p.phase_kind == "ternary_ss" for p in phase_specs)
        has_pure = any(p.phase_kind == "pure" for p in phase_specs)

        flags = []
        if has_pure:
            flags.append("has_pure")
        if has_binary_ss:
            flags.append("has_binary_ss")
        if has_ternary_ss:
            flags.append("has_ternary_ss")
        if not flags:
            flags.append("unknown")
        level2 = "__".join(flags)

        kinds = sorted(p.phase_kind for p in phase_specs)
        systems = sorted(p.system for p in phase_specs)
        signature = f"{n}phase__{'__'.join(kinds)}__{'__'.join(systems)}"

        class_label = f"{level1}__{level2}"
        return level1, level2, signature, class_label

    def generate_sample_from_specs(
        self,
        phase_specs: Sequence[PhaseSpec],
        phase_weights: Optional[Sequence[float]] = None,
        sample_id: str = "sample",
        min_phase_fraction: float = 0.10,
        apply_background: Optional[bool] = None,
        apply_noise: Optional[bool] = None,
        final_normalise: Optional[bool] = None,
    ) -> SampleRecord:
        instrument = self.sample_instrument()
        width_profile = self.sample_width_profile(phase_specs)
        instrument["width_scale"] = width_profile["global_width_scale"]

        phase_patterns = [
            self.generate_phase_pattern(
                p.composition,
                instrument=instrument,
                per_peak_fwhm_sigma=width_profile["per_peak_fwhm_sigma"],
                per_peak_intensity_sigma=width_profile["per_peak_intensity_sigma"],
            )
            for p in phase_specs
        ]

        if phase_weights is None:
            weights = self.sample_phase_weights(len(phase_specs), min_fraction=min_phase_fraction)
        else:
            weights = np.array(phase_weights, dtype=float)
            weights = (weights / np.sum(weights)).tolist()

        mixed = self.mix_phase_patterns(phase_patterns, weights)
        final_pattern = self.render_pattern(
            mixed,
            apply_background=apply_background,
            apply_noise=apply_noise,
            final_normalise=final_normalise,
        )
        level1, level2, signature, class_label = self.staged_labels_for_sample(phase_specs)

        return SampleRecord(
            sample_id=sample_id,
            n_phases=len(phase_specs),
            phase_specs=list(phase_specs),
            phase_weights=list(weights),
            is_single_phase=(len(phase_specs) == 1),
            has_solid_solution=any(p.phase_kind != "pure" for p in phase_specs),
            has_binary_ss=any(p.phase_kind == "binary_ss" for p in phase_specs),
            has_ternary_ss=any(p.phase_kind == "ternary_ss" for p in phase_specs),
            staged_label_level1=level1,
            staged_label_level2=level2,
            phase_signature=signature,
            class_label=class_label,
            pattern=final_pattern,
        )

    def _sample_distinct_phase_specs(
        self,
        n_phases: int,
        p_phase_kind: Sequence[float] = (0.15, 0.40, 0.45),
        min_component: float = 0.10,
        max_attempts: int = 1000,
    ) -> List[PhaseSpec]:
        chosen: List[PhaseSpec] = []
        seen = set()
        attempts = 0
        while len(chosen) < n_phases and attempts < max_attempts:
            spec = self.sample_random_phase_spec(p_phase_kind=p_phase_kind, min_component=min_component)
            key = (spec.phase_kind, spec.system, tuple(round(x, 6) for x in spec.composition))
            if key not in seen:
                chosen.append(spec)
                seen.add(key)
            attempts += 1
        if len(chosen) < n_phases:
            raise RuntimeError("Failed to sample enough distinct phases.")
        return chosen

    def generate_balanced_dataset(
        self,
        n_samples: int,
        p_n_phases: Sequence[float] = (0.35, 0.50, 0.15),
        p_phase_kind: Sequence[float] = (0.15, 0.40, 0.45),
        min_component: float = 0.10,
        min_phase_fraction: float = 0.10,
        n_renderings_per_assembly: Tuple[int, int] = (1, 3),
    ) -> List[SampleRecord]:
        """
        Generate a dataset using your current policy:
        - 35% single-phase
        - 50% two-phase
        - 15% three-phase
        - no phase below 10% in multiphase samples
        - staged labels (Option B)
        - more multiphase emphasis than the earlier default
        """
        probs = np.array(p_n_phases, dtype=float)
        probs = probs / probs.sum()
        n_phase_options = np.array([1, 2, 3], dtype=int)

        records: List[SampleRecord] = []
        i = 0
        while len(records) < n_samples:
            n_phases = int(self.rng.choice(n_phase_options, p=probs))
            specs = self._sample_distinct_phase_specs(
                n_phases=n_phases,
                p_phase_kind=p_phase_kind,
                min_component=min_component,
            )
            weights = self.sample_phase_weights(n_phases, min_fraction=min_phase_fraction)

            n_reps = int(self.rng.integers(n_renderings_per_assembly[0], n_renderings_per_assembly[1] + 1))
            for _ in range(n_reps):
                if len(records) >= n_samples:
                    break
                rec = self.generate_sample_from_specs(
                    phase_specs=specs,
                    phase_weights=weights,
                    sample_id=f"sample_{i:06d}",
                    min_phase_fraction=min_phase_fraction,
                )
                records.append(rec)
                i += 1
        return records

    # ------------------------------------------------------------------
    # Saving and counting utilities
    # ------------------------------------------------------------------
    def save_dataset(self, records: Sequence[SampleRecord], out_dir: str | Path, prefix: str = "biox") -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        meta_rows = []
        patterns = []
        for rec in records:
            meta = rec.to_metadata()
            ordered_phase_specs = [asdict(p) for p in rec.phase_specs]
            ordered_phase_weights = list(rec.phase_weights)

            meta["phase_specs"] = ordered_phase_specs

            # Expand ordered dominant/secondary/tertiary phase information into flat columns.
            # phase_1 is dominant, phase_2 is secondary, phase_3 is tertiary.
            for i in range(3):
                if i < len(ordered_phase_specs):
                    spec = ordered_phase_specs[i]
                    comp = spec["composition"]
                    meta[f"phase_{i+1}_kind"] = spec["phase_kind"]
                    meta[f"phase_{i+1}_system"] = spec["system"]
                    meta[f"phase_{i+1}_comp_Cl"] = comp[0]
                    meta[f"phase_{i+1}_comp_Br"] = comp[1]
                    meta[f"phase_{i+1}_comp_I"] = comp[2]
                    meta[f"phase_{i+1}_weight"] = ordered_phase_weights[i]
                else:
                    meta[f"phase_{i+1}_kind"] = None
                    meta[f"phase_{i+1}_system"] = None
                    meta[f"phase_{i+1}_comp_Cl"] = None
                    meta[f"phase_{i+1}_comp_Br"] = None
                    meta[f"phase_{i+1}_comp_I"] = None
                    meta[f"phase_{i+1}_weight"] = None

            meta_rows.append(meta)
            patterns.append(rec.pattern)

        meta_df = pd.DataFrame(meta_rows)
        meta_df["phase_specs_json"] = meta_df["phase_specs"].apply(json.dumps)
        meta_df = meta_df.drop(columns=["phase_specs"])
        meta_df.to_csv(out_dir / f"{prefix}_metadata.csv", index=False)
        np.save(out_dir / f"{prefix}_patterns.npy", np.stack(patterns))
        np.save(out_dir / f"{prefix}_theta.npy", self.theta)

    @staticmethod
    def n_choose_k(n: int, k: int) -> int:
        if k < 0 or k > n:
            return 0
        return math.comb(n, k)

    def count_single_phase_library(self, start: float = 0.1, stop: float = 0.8, step: float = 0.031) -> Dict[str, int]:
        xs = np.arange(start, stop + 0.5 * step, step)
        n_edge_each = len(xs)
        n_binary_ss = 3 * n_edge_each
        n_ternary_ss = 0
        for a in xs:
            for b in xs:
                if a + b < 1.0:
                    n_ternary_ss += 1
        n_pure = 3
        total = n_pure + n_binary_ss + n_ternary_ss
        return {
            "grid_points_on_edge": int(n_edge_each),
            "pure": int(n_pure),
            "binary_ss": int(n_binary_ss),
            "ternary_ss": int(n_ternary_ss),
            "total_single_phases": int(total),
        }

    def count_exhaustive_mixture_combinations(
        self,
        start: float = 0.1,
        stop: float = 0.8,
        step: float = 0.031,
        max_phases: int = 3,
    ) -> Dict[str, int]:
        counts = self.count_single_phase_library(start=start, stop=stop, step=step)
        n = counts["total_single_phases"]
        out = {"single_phase_library": int(n), "1_phase_samples": int(n)}
        if max_phases >= 2:
            out["2_phase_combinations"] = int(self.n_choose_k(n, 2))
        if max_phases >= 3:
            out["3_phase_combinations"] = int(self.n_choose_k(n, 3))
        out["note"] = (
            "These are unordered phase-combination counts only. "
            "If you also vary phase weights, noise, or instrument parameters, "
            "the number of possible patterns becomes effectively unbounded."
        )
        return out


def example_main() -> None:
    data_dir = Path(__file__).resolve().parent
    sim = BiOXPatternSimulator(data_dir=".", random_seed=42)

    print("Single-phase library counts:")
    print(json.dumps(sim.count_single_phase_library(), indent=2))
    print("\nExhaustive combination counts:")
    print(json.dumps(sim.count_exhaustive_mixture_combinations(max_phases=3), indent=2))

    records = sim.generate_balanced_dataset(
        n_samples=2000,
        p_n_phases=(0.35, 0.50, 0.15),
        p_phase_kind=(0.15, 0.40, 0.45),
        min_component=0.10,
        min_phase_fraction=0.10,
        n_renderings_per_assembly=(1, 2),
    )
    sim.save_dataset(records, out_dir="generated_dataset", prefix="biox_demo_balanced")
    print("\nSaved balanced demo dataset to ./generated_dataset")


if __name__ == "__main__":
    example_main()
