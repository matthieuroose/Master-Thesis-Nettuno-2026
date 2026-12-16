"""
NETTUNO Experiment 1: Aerodynamic Load Analysis (Surge Motion Explorer)
FLOW Research Group - VUB / ULB (BRUFACE)

Features:
- Single-channel inspection: Time Series (with raw vs. filtered overlay & delta residual) + FFT Spectrum.
- 6-DOF Multi-Channel Inspector: All 6 load channels side-by-side up to 3P.
- Computes Kinematic Coupling Factor (kappa_DOF) for all 6 load components.
- Decoupled output folders: Single-channel plots save into CHANNEL folders; 6-DOF saves into a dedicated 6DOF folder.
"""

from pathlib import Path
import re
import logging
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

# ==============================================================================
# 0. TYPOGRAPHY & PUBLICATION PLOT STYLING
# ==============================================================================
def set_plot_style():
    for logger_name in [
        "fontTools",
        "fontTools.subset",
        "fontTools.ttLib",
        "matplotlib.font_manager",
    ]:
        logging.getLogger(logger_name).setLevel(logging.ERROR)

    font_path = Path(r"C:\Users\matth\AppData\Local\Microsoft\Windows\Fonts\cmunrm.ttf")
    if font_path.exists():
        fm.fontManager.addfont(str(font_path))
        font_prop = fm.FontProperties(fname=str(font_path))
        cmu_font_name = font_prop.get_name()
    else:
        cmu_font_name = "serif"

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": [cmu_font_name, "DejaVu Serif", "Times New Roman"],
        "font.weight": 500,
        "axes.labelweight": 500,
        "axes.titleweight": 500,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.0,
        "figure.titlesize": 10,
        "grid.alpha": 0.35,
        "grid.linestyle": ":",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

set_plot_style()

# ==============================================================================
# 1. USER CONFIGURATION
# ==============================================================================
# --- EXECUTION FLAGS ---
PLOT_SINGLE_CHANNEL = False     # 2-panel run (Time + FFT) for selected CHANNEL
PLOT_6DOF_GRID      = True      # 6-DOF overview across Fx, Fy, Fz, Mx, My, Mz

FIG_SIZE       = (5.5, 5.0)
FIG_SIZE_6DOF  = (11.0, 6.5)

# Target Kinematics
TARGET_FREQ = 1.0               # Motion frequency: 0.5, 1.0, or 2.0 [Hz][cite: 4]
TARGET_AMP  = 0.048             # Target stroke for inspection [m][cite: 4]
CHANNEL     = "Fx"              # 'Fx' (Thrust [N]) or 'My' (Pitch Moment [Nm])[cite: 5]

# Rotor harmonics (240 RPM -> 1P = 4 Hz, 3P = 12 Hz)[cite: 4]
rpm = 240
P1 = rpm / 60.0
P2 = P1 * 2.0
P3 = P1 * 3.0
P6 = P1 * 6.0

# Kinematic Coupling Factor threshold for channel selection[cite: 5]
KAPPA_THRESHOLD = 0.20

TIME_WINDOW_SEC = 4.0 / TARGET_FREQ if TARGET_FREQ > 0 else 4.0

# --- LINEWIDTHS & RATIOS ---
LW_MAIN = 0.8
RATIO_VLINE = 0.75
RATIO_RAW = 0.60
INSET_LW_SCALE = 0.65

LW_VLINE = LW_MAIN * RATIO_VLINE
LW_RAW = LW_MAIN * RATIO_RAW
LW_INSET_MAIN = LW_MAIN * INSET_LW_SCALE
LW_INSET_VLINE = LW_VLINE * INSET_LW_SCALE

# --- FILTERING ---
ENABLE_FILTER = True
FILTER_CUTOFF = 20.0            # Zero-phase low-pass cutoff [Hz]
FILTER_ORDER  = 2

# --- CHANNEL-SPECIFIC LIMITS ---
if CHANNEL == "Fx":
    TIME_X_LIM = (0.0, TIME_WINDOW_SEC)
    TIME_Y_LIM = (-10.0, 80.0)
    TIME_X_TICKS = np.linspace(0.0, TIME_WINDOW_SEC, 9)
    TIME_Y_TICKS = np.linspace(-10.0, 80.0, 10)

    FREQ_X_LIM = (0.0, FILTER_CUTOFF)
    FREQ_Y_LIM = (0.0, 3.0)
    FREQ_X_TICKS = np.linspace(0.0, FILTER_CUTOFF, 6)
    FREQ_Y_TICKS = np.linspace(0.0, 3.0, 7)

elif CHANNEL == "My":
    TIME_X_LIM = (0.0, TIME_WINDOW_SEC)
    TIME_Y_LIM = (-10.0, 10.0)
    TIME_X_TICKS = np.linspace(0.0, TIME_WINDOW_SEC, 9)
    TIME_Y_TICKS = np.linspace(-10.0, 10.0, 5)

    FREQ_X_LIM = (0.0, FILTER_CUTOFF)
    FREQ_Y_LIM = (0.0, 3.0)
    FREQ_X_TICKS = np.linspace(0.0, FILTER_CUTOFF, 6)
    FREQ_Y_TICKS = np.linspace(0.0, 3.0, 7)

# Inset Zoom
ENABLE_INSET_ZOOM = True
INSET_X_LIM = (0.0, P3 + 2.0)
INSET_Y_LIM = (0.0, 2.0)
INSET_X_TICKS = [TARGET_FREQ, P1, P2, P3]
INSET_Y_TICKS = np.linspace(0.0, 2.0, 5)

# 6-DOF Shared Bounds
FREQ_6DOF_X_LIM = (0.0, P3 + 2.0)
FREQ_6DOF_X_TICKS = [TARGET_FREQ, P1, P2, P3]
HARMONIZE_MODE = "fixed"
FIXED_FORCE_Y_LIM  = (0.0, 3.0)
FIXED_MOMENT_Y_LIM = (0.0, 1.5)

# --- DIRECTORIES & SEPARATE EXPORT PATHS ---
DATA_DIR = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Experiments"
    r"\Experiment 1\surge\surge_data"
)

BASE_PLOTS_DIR = DATA_DIR.parent / "plots" / "plots_0411"

# 1. Output directory for Single Channel plots (channel-dependent)
OUTPUT_DIR_SINGLE = BASE_PLOTS_DIR / f"{CHANNEL}"

# 2. Output directory for 6-DOF overview plots (channel-independent)
OUTPUT_DIR_6DOF = BASE_PLOTS_DIR / "6DOF_spectra"

f_tag = str(TARGET_FREQ).replace(".", "d")
a_tag = f"A{int(TARGET_AMP * 1000)}mm" if TARGET_AMP is not None else "allAmps"
filter_tag = f"filtered{int(FILTER_CUTOFF)}" if ENABLE_FILTER else "unfiltered"

CUSTOM_PDF_NAME      = f"surge_{CHANNEL}_f{f_tag}_{a_tag}_{filter_tag}.pdf"
CUSTOM_6DOF_PDF_NAME = f"surge_6DOF_f{f_tag}_{a_tag}.pdf"

SHOW_PLOT = True


# ==============================================================================
# 2. SIGNAL PROCESSING HELPERS
# ==============================================================================
def filter_signal(signal: np.ndarray, fs: float, cutoff: float = FILTER_CUTOFF, order: int = FILTER_ORDER) -> np.ndarray:
    """Zero-phase low-pass Butterworth filter preserving 1P, 2P, and 3P rotor harmonics[cite: 4, 7]."""
    nyq = 0.5 * fs
    normal_cutoff = min(cutoff / nyq, 0.99)
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    dc_offset = np.mean(signal)
    return filtfilt(b, a, signal - dc_offset) + dc_offset


def compute_fft(time: np.ndarray, signal: np.ndarray, max_freq: float):
    """Computes discrete single-sided Fourier amplitude spectrum."""
    dt = float(np.median(np.diff(time)))
    n_samples = len(signal)
    detrended = signal - np.mean(signal)

    freqs = np.fft.rfftfreq(n_samples, d=dt)
    amplitudes = (2.0 / n_samples) * np.abs(np.fft.rfft(detrended))

    mask = (freqs >= 0.05) & (freqs <= max_freq)
    return freqs[mask], amplitudes[mask]


def extract_harmonic_peak(freqs: np.ndarray, amps: np.ndarray, target_f: float, delta_f: float = 0.12) -> float:
    """Extracts localized maximum amplitude in a narrow frequency band around target_f."""
    band_mask = (freqs >= (target_f - delta_f)) & (freqs <= (target_f + delta_f))
    if np.any(band_mask):
        return float(np.max(amps[band_mask]))
    return 0.0


def compute_kappa_coupling(freqs: np.ndarray, amps: np.ndarray, fe: float, p1: float, p3: float) -> tuple:
    """
    Computes Kinematic Coupling Factor:
        kappa_j^m = A_j(fe) / max(A_j(1P), A_j(3P))
    Returns (kappa, A_fe, A_1P, A_3P)[cite: 5].
    """
    a_fe = extract_harmonic_peak(freqs, amps, fe)
    a_1p = extract_harmonic_peak(freqs, amps, p1)
    a_3p = extract_harmonic_peak(freqs, amps, p3)

    denom = max(a_1p, a_3p, 1e-4)
    kappa = a_fe / denom
    return kappa, a_fe, a_1p, a_3p


def parse_case(file_path: Path) -> dict:
    stem = file_path.stem
    freq_match = re.search(r"F(\d+d\d+)", stem)
    amp_match = re.search(r"A(\d+d\d+)", stem)
    php_match = re.search(r"php([+-]?\d+)", stem)

    return {
        "path": file_path,
        "name": stem,
        "motion": stem.split("_")[0],
        "frequency": float(freq_match.group(1).replace("d", ".")) if freq_match else None,
        "amplitude": float(amp_match.group(1).replace("d", ".")) if amp_match else None,
        "php": int(php_match.group(1)) if php_match else None,
    }


def load_data(meta: dict) -> pd.DataFrame:
    col_names = ["time", "displacement", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    return pd.read_csv(meta["path"], names=col_names, header=None)


# ==============================================================================
# 3. PLOTTING ROUTINES
# ==============================================================================
def plot_and_export_surge(cases: list, export_pdf_path: Path):
    """Generates the standard 2-panel inspection plot (Time Series + Stem FFT)."""
    fig, (ax_time, ax_freq) = plt.subplots(2, 1, figsize=FIG_SIZE, layout="constrained")
    unit = "N" if CHANNEL in ["Fx", "Fy", "Fz"] else "Nm"
    color_cycle = ["#0000FF", "#008000", "#FF0000", "#9467BD", "#FF7F0E"]

    ax_inset = None
    if ENABLE_INSET_ZOOM:
        ax_inset = ax_freq.inset_axes([0.30, 0.38, 0.32, 0.55])
        ax_inset.set_facecolor("white")

    for idx, case in enumerate(cases):
        color = color_cycle[idx % len(color_cycle)]
        df = load_data(case)
        t = df["time"].values
        dt = float(np.median(np.diff(t)))
        fs = 1.0 / dt
        raw_sig = df[CHANNEL].values

        t_end = max(t[0] + TIME_WINDOW_SEC, t[-1] - 0.5)
        t_start = max(t[0], t_end - TIME_WINDOW_SEC)
        mask_vis = (t >= t_start) & (t <= t_end)
        t_rel = t[mask_vis] - t[mask_vis][0]

        amp_label = f"A = {int(case['amplitude'] * 1000)} mm" if case["amplitude"] > 0 else "Baseline (0 mm)"
        steady_mask = t >= t[int(len(t) * 0.25)]

        if ENABLE_FILTER:
            filt_sig = filter_signal(raw_sig, fs, cutoff=FILTER_CUTOFF, order=FILTER_ORDER)
            noise = raw_sig - filt_sig

            ax_time.plot(t_rel, raw_sig[mask_vis], color=color, alpha=0.20, linewidth=LW_RAW)
            ax_time.plot(t_rel, filt_sig[mask_vis], label="Signal", color=color, alpha=1.0, linewidth=LW_MAIN)
            ax_time.plot(t_rel, noise[mask_vis], color="gray", label=r"$\Delta$", alpha=0.55, linewidth=0.5)

            freqs, fft_raw = compute_fft(t[steady_mask], raw_sig[steady_mask], max_freq=FREQ_X_LIM[1])
            _, fft_filt = compute_fft(t[steady_mask], filt_sig[steady_mask], max_freq=FREQ_X_LIM[1])

            ax_freq.vlines(freqs, 0, fft_raw, colors=color, alpha=0.20, linewidth=LW_VLINE)
            ax_freq.vlines(freqs, 0, fft_filt, colors=color, alpha=1.0, linewidth=LW_VLINE, label="Signal")

            if ax_inset is not None:
                ax_inset.vlines(freqs, 0, fft_raw, colors=color, alpha=0.20, linewidth=LW_INSET_VLINE)
                ax_inset.vlines(freqs, 0, fft_filt, colors=color, alpha=1.0, linewidth=LW_INSET_VLINE)
        else:
            ax_time.plot(t_rel, raw_sig[mask_vis], label=amp_label, color=color, alpha=1.0, linewidth=LW_MAIN)
            freqs, fft_raw = compute_fft(t[steady_mask], raw_sig[steady_mask], max_freq=FREQ_X_LIM[1])
            ax_freq.vlines(freqs, 0, fft_raw, colors=color, alpha=1.0, linewidth=LW_VLINE, label=amp_label)

            if ax_inset is not None:
                ax_inset.vlines(freqs, 0, fft_raw, colors=color, alpha=1.0, linewidth=LW_INSET_VLINE)

    status_str = f" ($f_c = {int(FILTER_CUTOFF)}$ Hz)" if ENABLE_FILTER else ""
    ax_time.set_title(f"Surge {CHANNEL}{status_str} — $f_e = {TARGET_FREQ}$ Hz - $A = {TARGET_AMP}$ m")
    ax_time.set_xlabel("$t$ [s]")
    ax_time.set_ylabel(f"{CHANNEL} [{unit}]")
    ax_time.set_xlim(TIME_X_LIM)
    ax_time.set_ylim(TIME_Y_LIM)
    ax_time.set_xticks(TIME_X_TICKS)
    ax_time.set_yticks(TIME_Y_TICKS)
    ax_time.grid(True)
    ax_time.legend(loc="upper right", framealpha=0.9)

    ax_freq.set_title(f"{CHANNEL} Discrete FFT Spectrum")
    ax_freq.set_xlabel("$f$ [Hz]")
    ax_freq.set_ylabel(f"$A$ [{unit}]")
    ax_freq.axvline(TARGET_FREQ, color="red", linestyle="--", linewidth=LW_VLINE, label=r"$f_e$")
    ax_freq.axvline(P1, color="orange", linestyle=":", linewidth=LW_VLINE, label="1P")
    ax_freq.axvline(P2, color="orange", linestyle=":", linewidth=LW_VLINE, label="2P")
    ax_freq.axvline(P3, color="orange", linestyle=":", linewidth=LW_VLINE, label="3P")
    ax_freq.axvline(P6, color="orange", linestyle=":", linewidth=LW_VLINE, label="6P")
    ax_freq.set_xlim(FREQ_X_LIM)
    ax_freq.set_ylim(FREQ_Y_LIM)
    ax_freq.set_xticks(FREQ_X_TICKS)
    ax_freq.set_yticks(FREQ_Y_TICKS)
    ax_freq.grid(True)
    ax_freq.legend(loc="upper right", framealpha=0.9)

    if ax_inset is not None:
        ax_inset.set_xlim(INSET_X_LIM)
        ax_inset.set_ylim(INSET_Y_LIM)
        ax_inset.axvline(TARGET_FREQ, color="red", linestyle="--", linewidth=LW_INSET_VLINE)
        ax_inset.axvline(P1, color="orange", linestyle=":", linewidth=LW_INSET_VLINE)
        ax_inset.axvline(P2, color="orange", linestyle=":", linewidth=LW_INSET_VLINE)
        ax_inset.axvline(P3, color="orange", linestyle=":", linewidth=LW_INSET_VLINE)
        ax_inset.set_xticks(INSET_X_TICKS)
        ax_inset.set_yticks(INSET_Y_TICKS)
        ax_inset.tick_params(axis="both", which="major", labelsize=7.5)
        ax_inset.grid(True, alpha=0.5)

    export_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(export_pdf_path, format="pdf", bbox_inches="tight")
    print(f"\n[OK] Single-channel Vector PDF saved to:\n  --> {export_pdf_path.resolve()}\n")

    if SHOW_PLOT and not PLOT_6DOF_GRID:
        plt.show()
    else:
        plt.close(fig)


def plot_6dof_fft_overview(case: dict, export_pdf_path: Path):
    """
    Renders discrete Fourier spectra for all 6 load components up to 3P.
    Calculates and displays the Kinematic Coupling Factor kappa_DOF[cite: 5].
    """
    fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE_6DOF, layout="constrained")
    dof_grid = [
        ("Fx", "Thrust Force", "N", axes[0, 0]),
        ("Fy", "Lateral Force", "N", axes[0, 1]),
        ("Fz", "Vertical Force", "N", axes[0, 2]),
        ("Mx", "Roll Moment", "Nm", axes[1, 0]),
        ("My", "Pitch Moment", "Nm", axes[1, 1]),
        ("Mz", "Yaw Moment", "Nm", axes[1, 2]),
    ]

    df = load_data(case)
    t = df["time"].values
    steady_mask = t >= t[int(len(t) * 0.25)]
    color = "#0000FF"

    spectra = {}
    kappa_results = {}

    # Print summary header to console
    print("\n" + "="*70)
    print(f"KINEMATIC COUPLING FACTOR SUMMARY (Surge fe = {TARGET_FREQ} Hz, A = {case['amplitude']*1000:.0f} mm)")
    print(f"Decision Rule: Retained if kappa_DOF >= {KAPPA_THRESHOLD:.2f}")
    print("-"*70)
    print(f"{'Channel':<8} | {'A(fe) [N/Nm]':<14} | {'max(1P,3P)':<14} | {'kappa_DOF':<10} | {'Decision'}")
    print("-"*70)

    for ch_name, _, _, _ in dof_grid:
        sig = df[ch_name].values[steady_mask]
        freqs, fft_vals = compute_fft(t[steady_mask], sig, max_freq=FREQ_6DOF_X_LIM[1])
        spectra[ch_name] = (freqs, fft_vals)

        # Compute kappa factor[cite: 5]
        kappa, a_fe, a_1p, a_3p = compute_kappa_coupling(freqs, fft_vals, TARGET_FREQ, P1, P3)
        retained = kappa >= KAPPA_THRESHOLD
        decision_str = "RETAIN" if retained else "DISCARD"
        kappa_results[ch_name] = (kappa, a_fe, max(a_1p, a_3p), retained)

        print(f"{ch_name:<8} | {a_fe:<14.4f} | {max(a_1p, a_3p):<14.4f} | {kappa:<10.3f} | {decision_str}")

    print("="*70 + "\n")

    if HARMONIZE_MODE == "fixed":
        y_lim_force = FIXED_FORCE_Y_LIM
        y_lim_moment = FIXED_MOMENT_Y_LIM
    else:
        max_force = max(np.max(spectra[ch][1]) for ch in ["Fx", "Fy", "Fz"])
        max_moment = max(np.max(spectra[ch][1]) for ch in ["Mx", "My", "Mz"])
        y_lim_force = (0.0, float(np.ceil(max_force * 1.15 * 10) / 10.0))
        y_lim_moment = (0.0, float(np.ceil(max_moment * 1.15 * 10) / 10.0))

    for ch_name, label, unit, ax in dof_grid:
        freqs, fft_vals = spectra[ch_name]
        kappa, _, _, retained = kappa_results[ch_name]

        ax.vlines(freqs, 0, fft_vals, colors=color, linewidth=LW_VLINE, label=f"${ch_name}$")

        ax.axvline(TARGET_FREQ, color="red", linestyle="--", linewidth=LW_VLINE, label=rf"$f_e$ ({TARGET_FREQ} Hz)")
        ax.axvline(P1, color="orange", linestyle=":", linewidth=LW_VLINE, label=f"1P ({P1:.0f} Hz)")
        ax.axvline(P2, color="orange", linestyle=":", linewidth=LW_VLINE, label=f"2P ({P2:.0f} Hz)")
        ax.axvline(P3, color="orange", linestyle=":", linewidth=LW_VLINE, label=f"3P ({P3:.0f} Hz)")

        # Title includes kappa factor and verdict[cite: 5]
        ax.set_title(f"{label} (${ch_name}$)", fontsize=9.0)
        ax.set_xlabel("$f$ [Hz]")
        ax.set_ylabel(f"$A$ [{unit}]")
        ax.set_xlim(FREQ_6DOF_X_LIM)
        ax.set_xticks(FREQ_6DOF_X_TICKS)
        ax.set_ylim(y_lim_force if unit == "N" else y_lim_moment)
        ax.grid(True)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=7.0)

    fig.suptitle(
        f"Harmonized 6-DOF Load Spectra ($0\\to3$P) — Surge $f_e = {TARGET_FREQ}$ Hz, $A = {case['amplitude']*1000:.0f}$ mm",
        fontsize=11,
        weight=600,
    )

    export_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(export_pdf_path, format="pdf", bbox_inches="tight")
    print(f"[OK] Harmonized 6-DOF Vector PDF saved to:\n  --> {export_pdf_path.resolve()}\n")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


# ==============================================================================
# 4. MAIN EXECUTION
# ==============================================================================
def main():
    csv_paths = list(DATA_DIR.glob("*.csv"))
    if not csv_paths:
        print(f"No CSV files found in '{DATA_DIR}'. Check the path.")
        return

    all_cases = [parse_case(p) for p in csv_paths]

    # Filter strictly for pure surge runs matching user frequency[cite: 4]
    freq_cases = [
        c for c in all_cases
        if c["motion"] == "surge"
        and c["php"] is None
        and c["frequency"] is not None
        and np.isclose(c["frequency"], TARGET_FREQ)
    ]

    freq_cases = sorted(freq_cases, key=lambda x: x["amplitude"] if x["amplitude"] is not None else 0.0)

    if not freq_cases:
        print(f"No matching surge runs found for f = {TARGET_FREQ} Hz.")
        return

    print(f"Loaded {len(freq_cases)} surge case(s) at fe = {TARGET_FREQ} Hz.")

    selected_cases = [c for c in freq_cases if np.isclose(c["amplitude"], TARGET_AMP)]
    if not selected_cases:
        print(f"No matching case found for TARGET_AMP = {TARGET_AMP} m.")
        return

    target_case = selected_cases[0]

    # 1. Single Channel Plot (Time Series + FFT) -> Saved into Channel Folder
    if PLOT_SINGLE_CHANNEL:
        export_path = OUTPUT_DIR_SINGLE / CUSTOM_PDF_NAME
        plot_and_export_surge([target_case], export_path)

    # 2. 6-DOF Multi-Channel FFT Grid up to 3P -> Saved into dedicated 6DOF Folder
    if PLOT_6DOF_GRID:
        export_6dof_path = OUTPUT_DIR_6DOF / CUSTOM_6DOF_PDF_NAME
        plot_6dof_fft_overview(target_case, export_6dof_path)


if __name__ == "__main__":
    main()