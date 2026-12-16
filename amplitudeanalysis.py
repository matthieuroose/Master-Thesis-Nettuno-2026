"""
NETTUNO Experiment 1: Combined Surge & Pitch 1P-Normalized Sweep Analysis
FLOW Research Group - VUB / ULB (BRUFACE)

Dual Side-by-Side 1P-Normalized Ratio Plots:
- Left Subplot (a): Amplitude Sweep at constant TARGET_FREQ.
- Right Subplot (b): Frequency Sweep at constant TARGET_AMP.
- Baseline at 1.0 (A_1P / A_1P = 1.0).
"""

from pathlib import Path
import sys
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# 0. HELPER IMPORTS & STYLING
# ==============================================================================
STYLE_HELPER_DIR = Path(r"C:\Users\matth\Documents\5. Python and Matlab\Python Helpers")
IO_HELPER_DIR = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Masters-Thesis-Nettuno-2026"
)

for helper_dir in (STYLE_HELPER_DIR, IO_HELPER_DIR):
    if str(helper_dir) not in sys.path:
        sys.path.insert(0, str(helper_dir))

from style_template import set_plot_style
import nettuno_io  # noqa: F401
from nettuno_io import get_script_plot_dir

print("Successful load!")

set_plot_style()

# ==============================================================================
# 1. PHYSICAL CONSTANTS, DATASET FLAGS & EXPERIMENTAL PATHS
# ==============================================================================
U_INF = 3.90          # Nominal wind tunnel inflow velocity [m/s]
D_HUB = 2.19          # Hub height [m] for pitch velocity transformation
D_ROTOR = 2.381       # Model rotor diameter [m]
RPM = 240.0           # Rated rotor speed [RPM]
F_1P = RPM / 60.0     # 4.00 Hz
F_2P = 2.0 * F_1P     # 8.00 Hz
F_3P = 3.0 * F_1P     # 12.00 Hz

EXPERIMENT_1_ROOT = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Experiments\Experiment 1"
)

# Toggle which raw data folders under motion_data / Experiment 1 to import
DATA_FLAGS = {
    "surge_data": True,
    "pitch_data": True,
    "surge_bladepitch_data": False,
}

# --- QUICK ANALYSIS FLAGS (CHANGE HERE BEFORE RUNNING) ---
# Which motion(s) to analyze: "surge", "pitch", or "both"
ANALYSIS_MODE = "both"

# Which sweep to plot: "both", "A" (amplitude sweep only), or "f" (frequency sweep only)
SWEEP_MODE = "both"

# Sweep reference values
SURGE_TARGET_FREQ = 1.0     # [Hz] for surge amplitude sweep
SURGE_TARGET_AMP  = 0.032   # [m] (32 mm) for surge frequency sweep

PITCH_TARGET_FREQ = 1.0     # [Hz] for pitch amplitude sweep
PITCH_TARGET_AMP  = 1.3     # [deg] for pitch frequency sweep

CHANNEL = "Fx"              # 'Fx' (Thrust [N]), 'My' (Pitch Moment [Nm]), etc.
LINEWIDTH = 1.0
MARKERSIZE = 4.0
SHOW_PLOT = True


def resolve_motion_folder(folder_name: str) -> Path:
    candidates = [
        EXPERIMENT_1_ROOT / "motion_data" / folder_name,
        EXPERIMENT_1_ROOT / folder_name,
        EXPERIMENT_1_ROOT / folder_name.replace("_data", "") / folder_name,
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return EXPERIMENT_1_ROOT / "motion_data" / folder_name


SURGE_DATA_DIR = resolve_motion_folder("surge_data")
PITCH_DATA_DIR = resolve_motion_folder("pitch_data")
SURGE_BLADEPITCH_DATA_DIR = resolve_motion_folder("surge_bladepitch_data")

_active_tag = "_".join(k.replace("_data", "") for k, enabled in DATA_FLAGS.items() if enabled) or "none"
OUTPUT_DIR = get_script_plot_dir(__file__) / _active_tag
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. SIGNAL PROCESSING & FILE PARSING HELPERS
# ==============================================================================
def compute_fft(time: np.ndarray, signal: np.ndarray, max_freq: float):
    dt = float(np.median(np.diff(time)))
    n_samples = len(signal)
    detrended = signal - np.mean(signal)

    freqs = np.fft.rfftfreq(n_samples, d=dt)
    amplitudes = (2.0 / n_samples) * np.abs(np.fft.rfft(detrended))
    mask = (freqs >= 0.05) & (freqs <= max_freq)
    return freqs[mask], amplitudes[mask]


def extract_peak(freqs: np.ndarray, amps: np.ndarray, target_f: float, delta_f: float = 0.15) -> float:
    mask = (freqs >= target_f - delta_f) & (freqs <= target_f + delta_f)
    return float(np.max(amps[mask])) if np.any(mask) else 1e-6


def parse_case(file_path: Path) -> dict:
    stem = file_path.stem
    freq_match = re.search(r"F(\d+d\d+)", stem)
    amp_match = re.search(r"A(\d+d\d+)", stem)
    php_match = re.search(r"php([+-]?\d+)", stem)
    return {
        "path": file_path,
        "name": stem,
        "motion": stem.split("_")[0].lower(),
        "frequency": float(freq_match.group(1).replace("d", ".")) if freq_match else None,
        "amplitude": float(amp_match.group(1).replace("d", ".")) if amp_match else None,
        "php": int(php_match.group(1)) if php_match else None,
    }


def load_data(meta: dict) -> pd.DataFrame:
    sample = pd.read_csv(meta["path"], nrows=2, header=None)
    if sample.shape[1] >= 9:
        col_names = ["time", "displacement", "pitch_sp", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    else:
        col_names = ["time", "displacement", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    return pd.read_csv(meta["path"], names=col_names, header=None)


def load_motion_cases(motion: str) -> list[dict]:
    if motion == "surge":
        if not DATA_FLAGS.get("surge_data", False) or not SURGE_DATA_DIR.is_dir():
            return []
        csv_paths = sorted(SURGE_DATA_DIR.glob("*.csv"))
        return [
            c for c in (parse_case(p) for p in csv_paths)
            if c["motion"] == "surge"
            and c["php"] is None
            and c["frequency"] is not None
            and c["amplitude"] is not None
            and 0.0 < c["amplitude"] <= 0.10
        ]

    if motion == "pitch":
        if not DATA_FLAGS.get("pitch_data", False) or not PITCH_DATA_DIR.is_dir():
            return []
        csv_paths = sorted(PITCH_DATA_DIR.glob("*.csv"))
        return [
            c for c in (parse_case(p) for p in csv_paths)
            if c["motion"] == "pitch"
            and c["php"] is None
            and c["frequency"] is not None
            and c["amplitude"] is not None
            and 0.0 < c["amplitude"] <= 10.0
        ]

    raise ValueError(f"Unsupported motion '{motion}'. Expected 'surge' or 'pitch'.")


def extract_harmonic_series(cases: list[dict], sweep_mode: str, fixed_freq: float, motion: str):
    coord_vals = []
    a_ex_list, a_2ex_list, a_1p_list, a_2p_list = [], [], [], []

    is_amp_sweep = (sweep_mode.upper() == "A")

    for case in cases:
        f_ex = fixed_freq if is_amp_sweep else case["frequency"]
        if is_amp_sweep:
            val = (case["amplitude"] * 1000.0) if motion == "surge" else case["amplitude"]
        else:
            val = case["frequency"]

        if val is None or val <= 0:
            continue

        df = load_data(case)
        t = df["time"].values
        steady_mask = t >= t[int(len(t) * 0.25)]
        sig = df[CHANNEL].values[steady_mask]

        freqs, amps = compute_fft(t[steady_mask], sig, max_freq=F_2P + 2.0)

        coord_vals.append(val)
        a_ex_list.append(extract_peak(freqs, amps, f_ex))
        a_2ex_list.append(extract_peak(freqs, amps, 2.0 * f_ex))
        a_1p_list.append(extract_peak(freqs, amps, F_1P))
        a_2p_list.append(extract_peak(freqs, amps, F_2P))

    if not coord_vals:
        return np.array([]), np.array([]), np.array([]), np.array([])

    sort_idx = np.argsort(coord_vals)
    coords_sorted = np.array(coord_vals)[sort_idx]
    a_ex = np.array(a_ex_list)[sort_idx]
    a_2ex = np.array(a_2ex_list)[sort_idx]
    a_1p = np.array(a_1p_list)[sort_idx]
    a_2p = np.array(a_2p_list)[sort_idx]

    norm_ex = a_ex / np.maximum(a_1p, 1e-4)
    norm_2ex = a_2ex / np.maximum(a_1p, 1e-4)
    norm_2p = a_2p / np.maximum(a_1p, 1e-4)

    return coords_sorted, norm_ex, norm_2ex, norm_2p


# ==============================================================================
# 3. PLOTTING ROUTINE
# ==============================================================================
def plot_motion_sweeps(motion: str, all_cases: list[dict], export_pdf_path: Path):
    target_freq = SURGE_TARGET_FREQ if motion == "surge" else PITCH_TARGET_FREQ
    target_amp = SURGE_TARGET_AMP if motion == "surge" else PITCH_TARGET_AMP

    amp_cases = [c for c in all_cases if np.isclose(c["frequency"], target_freq)]
    freq_cases = [c for c in all_cases if np.isclose(c["amplitude"], target_amp)]

    show_amp = SWEEP_MODE.lower() in {"both", "a"}
    show_freq = SWEEP_MODE.lower() in {"both", "f"}
    active_panels = int(show_amp) + int(show_freq)
    if active_panels == 0:
        raise ValueError(f"Invalid SWEEP_MODE '{SWEEP_MODE}'. Use 'both', 'A', or 'f'.")

    fig, axes = plt.subplots(1, active_panels, figsize=(5.8 * active_panels, 4.2), layout="constrained")
    axes_list = list(np.atleast_1d(axes))
    panel_idx = 0

    x_amp, norm_ex_a, norm_2ex_a, norm_2p_a = extract_harmonic_series(amp_cases, "A", target_freq, motion)
    x_freq, norm_ex_f, norm_2ex_f, norm_2p_f = extract_harmonic_series(freq_cases, "f", target_freq, motion)

    max_candidates = [2.5]
    for arr in [norm_ex_a, norm_2ex_a, norm_2p_a, norm_ex_f, norm_2ex_f, norm_2p_f]:
        if len(arr) > 0:
            max_candidates.append(float(np.max(arr)) * 1.25)
    max_y_norm = max(max_candidates)

    if show_amp:
        ax_amp = axes_list[panel_idx]
        panel_idx += 1
        if len(x_amp) > 0:
            idx_a = np.arange(len(x_amp))
            if motion == "surge":
                labels_a = [f"{int(v)}" if float(v).is_integer() else f"{v:.1f}" for v in x_amp]
                xlabel_a = r"Motion Stroke $A_\mathrm{ex}$ [mm]"
            else:
                labels_a = [f"{v:.1f}" if not float(v).is_integer() else f"{int(v)}" for v in x_amp]
                xlabel_a = r"Pitch Amplitude $A_\mathrm{pitch}\ [^\circ]$"

            ax_amp.axhline(1.0, color="g", linestyle="-", linewidth=1.2,
                           label=r"$\mathcal{A}_{1\mathrm{P}} / \mathcal{A}_{1\mathrm{P}} \equiv 1.0$")
            ax_amp.plot(idx_a, norm_ex_a, marker="o", markersize=MARKERSIZE, linewidth=LINEWIDTH, color="r",
                        label=r"$\mathcal{R}_{1\mathrm{P}} = \mathcal{A}_\mathrm{ex} / \mathcal{A}_{1\mathrm{P}}$")
            ax_amp.plot(idx_a, norm_2ex_a, marker="d", markersize=MARKERSIZE, linewidth=LINEWIDTH, color="orange",
                        label=r"$\mathcal{A}_{2f_\mathrm{ex}} / \mathcal{A}_{1\mathrm{P}}$")
            ax_amp.plot(idx_a, norm_2p_a, marker="^", markersize=MARKERSIZE, linewidth=LINEWIDTH, color="b",
                        label=r"$\mathcal{A}_{2\mathrm{P}} / \mathcal{A}_{1\mathrm{P}}$")

            ax_amp.set_title(rf"{motion.capitalize()} Amplitude Sweep — {CHANNEL} ($f_\mathrm{{ex}} = {target_freq}$ Hz)")
            ax_amp.set_xlabel(xlabel_a)
            ax_amp.set_ylabel(r"Harmonic Ratio relative to $1\mathrm{P}$ [-]")
            ax_amp.set_xticks(idx_a)
            ax_amp.set_xticklabels(labels_a)
            ax_amp.set_xlim(-0.4, len(idx_a) - 0.6)
            ax_amp.set_ylim(0.0, max_y_norm)
            ax_amp.grid(True)
            ax_amp.legend(loc="upper left", framealpha=0.9)

    if show_freq:
        ax_freq = axes_list[panel_idx]
        if len(x_freq) > 0:
            idx_f = np.arange(len(x_freq))
            labels_f = [f"{v:.1f}" if not float(v).is_integer() else f"{int(v)}" for v in x_freq]
            amp_tag_title = f"{int(target_amp * 1000)} mm" if motion == "surge" else f"{target_amp}^\\circ"

            ax_freq.axhline(1.0, color="g", linestyle="-", linewidth=1.2,
                            label=r"$\mathcal{A}_{1\mathrm{P}} / \mathcal{A}_{1\mathrm{P}} \equiv 1.0$")
            ax_freq.plot(idx_f, norm_ex_f, marker="o", markersize=MARKERSIZE, linewidth=LINEWIDTH, color="r",
                         label=r"$\mathcal{R}_{1\mathrm{P}} = \mathcal{A}_\mathrm{ex} / \mathcal{A}_{1\mathrm{P}}$")
            ax_freq.plot(idx_f, norm_2ex_f, marker="d", markersize=MARKERSIZE, linewidth=LINEWIDTH, color="orange",
                         label=r"$\mathcal{A}_{2f_\mathrm{ex}} / \mathcal{A}_{1\mathrm{P}}$")
            ax_freq.plot(idx_f, norm_2p_f, marker="^", markersize=MARKERSIZE, linewidth=LINEWIDTH, color="b",
                         label=r"$\mathcal{A}_{2\mathrm{P}} / \mathcal{A}_{1\mathrm{P}}$")

            ax_freq.set_title(rf"{motion.capitalize()} Frequency Sweep — {CHANNEL} ($A_\mathrm{{ex}} = {amp_tag_title}$)")
            ax_freq.set_xlabel(r"Excitation Frequency $f_\mathrm{ex}$ [Hz]")
            ax_freq.set_ylabel(r"Harmonic Ratio relative to $1\mathrm{P}$ [-]")
            ax_freq.set_xticks(idx_f)
            ax_freq.set_xticklabels(labels_f)
            ax_freq.set_xlim(-0.4, len(idx_f) - 0.6)
            ax_freq.set_ylim(0.0, max_y_norm)
            ax_freq.grid(True)
            ax_freq.legend(loc="upper left", framealpha=0.9)

    export_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(export_pdf_path, format="pdf", bbox_inches="tight")
    print(f"[OK] Saved {motion} sweep PDF -> {export_pdf_path.resolve()}")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


# ==============================================================================
# 4. MAIN EXECUTION
# ==============================================================================
def main():
    mode = ANALYSIS_MODE.lower()
    if mode not in {"surge", "pitch", "both"}:
        raise ValueError(f"Invalid ANALYSIS_MODE '{ANALYSIS_MODE}'. Use 'surge', 'pitch', or 'both'.")

    motions_to_run = ["surge", "pitch"] if mode == "both" else [mode]

    for motion in motions_to_run:
        cases = load_motion_cases(motion)
        if not cases:
            print(f"[Warning] No matching '{motion}' cases loaded. Check DATA_FLAGS and folders.")
            continue

        target_freq = SURGE_TARGET_FREQ if motion == "surge" else PITCH_TARGET_FREQ
        target_amp = SURGE_TARGET_AMP if motion == "surge" else PITCH_TARGET_AMP
        f_str = str(target_freq).replace(".", "d")
        a_str = f"A{int(target_amp * 1000)}mm" if motion == "surge" else f"A{str(target_amp).replace('.', 'd')}deg"
        out_pdf = OUTPUT_DIR / f"{motion}_sweep_{CHANNEL}_f{f_str}_vs_{a_str}_{SWEEP_MODE}.pdf"

        print(f"Loaded {len(cases)} {motion} run(s). Generating sweep plot...")
        plot_motion_sweeps(motion, cases, out_pdf)


if __name__ == "__main__":
    main()