"""
NETTUNO Experiment 1: Unified Surge & Pitch Aerodynamic Scaling & Diagnostics
FLOW Research Group - VUB / ULB (BRUFACE)

Outputs:
1. Figure 1: Dominance Ratio Diagnostic: R_motion = A(f_ex)/max(A(1P..3P)) vs. epsilon.
2. Figure 2: Unified Kinematic Velocity Scaling with Linear Fit.
3. Figure 3: Reduced Frequency Diagnostic (f_r = f_ex * D / U_inf).
4. CSV: valid_runs_index.csv containing processed cases.
"""

from pathlib import Path
import sys
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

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

ENABLE_FILTER = True
FILTER_CUTOFF = 20.0  # Zero-phase low-pass cutoff [Hz]
FILTER_ORDER = 2

EXPERIMENT_1_ROOT = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Experiments\Experiment 1"
)
# Toggle which raw data folders under motion_data to import
DATA_FLAGS = {
    "surge_data": True,
    "pitch_data": True,
    "surge_bladepitch_data": False,
}

SURGE_DATA_DIR = EXPERIMENT_1_ROOT / "surge_data"
PITCH_DATA_DIR = EXPERIMENT_1_ROOT / "pitch_data"
SURGE_BLADEPITCH_DATA_DIR = EXPERIMENT_1_ROOT / "surge_bladepitch_data"

_active_tag = "_".join(k.replace("_data", "") for k, enabled in DATA_FLAGS.items() if enabled) or "none"
# Creates and returns:
# ...\Master's Thesis - Data-Driven Modelling Nettuno\Plots\R_combined_surge_pitch
OUTPUT_DIR = get_script_plot_dir(__file__)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. SIGNAL PROCESSING & HARMONIC EXTRACTION HELPERS
# ==============================================================================
def filter_signal(signal: np.ndarray, fs: float, cutoff: float = FILTER_CUTOFF, order: int = FILTER_ORDER) -> np.ndarray:
    nyq = 0.5 * fs
    normal_cutoff = min(cutoff / nyq, 0.99)
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    dc_offset = np.mean(signal)
    return filtfilt(b, a, signal - dc_offset) + dc_offset


def compute_fft(time: np.ndarray, signal: np.ndarray, max_freq: float = 20.0):
    dt = float(np.median(np.diff(time)))
    n_samples = len(signal)
    detrended = signal - np.mean(signal)

    freqs = np.fft.rfftfreq(n_samples, d=dt)
    amps = (2.0 / n_samples) * np.abs(np.fft.rfft(detrended))

    mask = (freqs >= 0.05) & (freqs <= max_freq)
    return freqs[mask], amps[mask]


def extract_harmonic_peak(freqs: np.ndarray, amps: np.ndarray, target_f: float, delta_f: float = 0.12) -> float:
    mask = (freqs >= (target_f - delta_f)) & (freqs <= (target_f + delta_f))
    if np.any(mask):
        return float(np.max(amps[mask]))
    return 0.0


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


def load_dataset(meta: dict) -> pd.DataFrame:
    sample = pd.read_csv(meta["path"], nrows=2, header=None)
    if sample.shape[1] >= 9:
        col_names = ["time", "displacement", "pitch_sp", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    else:
        col_names = ["time", "displacement", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    return pd.read_csv(meta["path"], names=col_names, header=None)


# ==============================================================================
# 3. SPECTRAL EXTRACTION ENGINE ACROSS ENVELOPE
# ==============================================================================
def process_all_runs() -> pd.DataFrame:
    records = []

    if DATA_FLAGS.get("surge_data", False) and SURGE_DATA_DIR.is_dir():
        for p in sorted(SURGE_DATA_DIR.glob("*.csv")):
            meta = parse_case(p)
            if (
                meta["motion"] != "surge"
                or meta["php"] is not None
                or meta["frequency"] is None
                or meta["amplitude"] is None
            ):
                continue

            if meta["amplitude"] <= 0.0 or meta["amplitude"] > 0.10:
                continue

            f_ex = meta["frequency"]
            A_m = meta["amplitude"]
            v_hub = 2.0 * np.pi * f_ex * A_m
            epsilon = v_hub / U_INF
            f_r = (f_ex * D_ROTOR) / U_INF

            df = load_dataset(meta)
            t = df["time"].values
            dt = float(np.median(np.diff(t)))
            fs = 1.0 / dt
            steady_mask = t >= t[int(len(t) * 0.25)]

            for ch in ["Fx", "Mx"]:
                sig = df[ch].values
                if ENABLE_FILTER:
                    sig = filter_signal(sig, fs, cutoff=FILTER_CUTOFF)

                freqs, amps = compute_fft(t[steady_mask], sig[steady_mask], max_freq=FILTER_CUTOFF)
                idx_dom = np.argmax(amps)
                f_dom = freqs[idx_dom]

                records.append({
                    "case_name": meta["name"],
                    "file_path": str(p),
                    "motion": "surge",
                    "channel": ch,
                    "f_ex": f_ex,
                    "f_r": f_r,
                    "A_physical": A_m * 1000.0,
                    "A_unit": "mm",
                    "V_hub": v_hub,
                    "epsilon": epsilon,
                    "f_dom": f_dom,
                    "f_dom_norm": f_dom / F_1P,
                    "A_fex": extract_harmonic_peak(freqs, amps, f_ex),
                    "A_2fex": extract_harmonic_peak(freqs, amps, 2.0 * f_ex),
                    "A_1p": extract_harmonic_peak(freqs, amps, F_1P),
                    "A_2p": extract_harmonic_peak(freqs, amps, F_2P),
                    "A_3p": extract_harmonic_peak(freqs, amps, F_3P),
                    "is_lockin": (f_dom < 0.85 * F_1P),
                })

    if DATA_FLAGS.get("pitch_data", False) and PITCH_DATA_DIR.is_dir():
        for p in sorted(PITCH_DATA_DIR.glob("*.csv")):
            meta = parse_case(p)
            if (
                meta["motion"] != "pitch"
                or meta["php"] is not None
                or meta["frequency"] is None
                or meta["amplitude"] is None
            ):
                continue

            if meta["amplitude"] <= 0.0 or meta["amplitude"] > 10.0:
                continue

            f_ex = meta["frequency"]
            A_deg = meta["amplitude"]
            A_rad = np.deg2rad(A_deg)
            v_hub = 2.0 * np.pi * f_ex * A_rad * D_HUB
            epsilon = v_hub / U_INF
            f_r = (f_ex * D_ROTOR) / U_INF

            df = load_dataset(meta)
            t = df["time"].values
            dt = float(np.median(np.diff(t)))
            fs = 1.0 / dt
            steady_mask = t >= t[int(len(t) * 0.25)]

            for ch in ["Fx", "Mx"]:
                sig = df[ch].values
                if ENABLE_FILTER:
                    sig = filter_signal(sig, fs, cutoff=FILTER_CUTOFF)

                freqs, amps = compute_fft(t[steady_mask], sig[steady_mask], max_freq=FILTER_CUTOFF)
                idx_dom = np.argmax(amps)
                f_dom = freqs[idx_dom]

                records.append({
                    "case_name": meta["name"],
                    "file_path": str(p),
                    "motion": "pitch",
                    "channel": ch,
                    "f_ex": f_ex,
                    "f_r": f_r,
                    "A_physical": A_deg,
                    "A_unit": "deg",
                    "V_hub": v_hub,
                    "epsilon": epsilon,
                    "f_dom": f_dom,
                    "f_dom_norm": f_dom / F_1P,
                    "A_fex": extract_harmonic_peak(freqs, amps, f_ex),
                    "A_2fex": extract_harmonic_peak(freqs, amps, 2.0 * f_ex),
                    "A_1p": extract_harmonic_peak(freqs, amps, F_1P),
                    "A_2p": extract_harmonic_peak(freqs, amps, F_2P),
                    "A_3p": extract_harmonic_peak(freqs, amps, F_3P),
                    "is_lockin": (f_dom < 0.85 * F_1P),
                })

    if DATA_FLAGS.get("surge_bladepitch_data", False) and SURGE_BLADEPITCH_DATA_DIR.is_dir():
        for p in sorted(SURGE_BLADEPITCH_DATA_DIR.glob("*.csv")):
            meta = parse_case(p)
            if (
                meta["motion"] != "surge"
                or meta["php"] is None
                or meta["frequency"] is None
                or meta["amplitude"] is None
            ):
                continue

            if meta["amplitude"] <= 0.0 or meta["amplitude"] > 0.10:
                continue

            f_ex = meta["frequency"]
            A_m = meta["amplitude"]
            v_hub = 2.0 * np.pi * f_ex * A_m
            epsilon = v_hub / U_INF
            f_r = (f_ex * D_ROTOR) / U_INF

            df = load_dataset(meta)
            t = df["time"].values
            dt = float(np.median(np.diff(t)))
            fs = 1.0 / dt
            steady_mask = t >= t[int(len(t) * 0.25)]

            for ch in ["Fx", "Mx"]:
                sig = df[ch].values
                if ENABLE_FILTER:
                    sig = filter_signal(sig, fs, cutoff=FILTER_CUTOFF)

                freqs, amps = compute_fft(t[steady_mask], sig[steady_mask], max_freq=FILTER_CUTOFF)
                idx_dom = np.argmax(amps)
                f_dom = freqs[idx_dom]

                records.append({
                    "case_name": meta["name"],
                    "file_path": str(p),
                    "motion": "surge_bladepitch",
                    "channel": ch,
                    "f_ex": f_ex,
                    "f_r": f_r,
                    "A_physical": A_m * 1000.0,
                    "A_unit": "mm",
                    "V_hub": v_hub,
                    "epsilon": epsilon,
                    "f_dom": f_dom,
                    "f_dom_norm": f_dom / F_1P,
                    "A_fex": extract_harmonic_peak(freqs, amps, f_ex),
                    "A_2fex": extract_harmonic_peak(freqs, amps, 2.0 * f_ex),
                    "A_1p": extract_harmonic_peak(freqs, amps, F_1P),
                    "A_2p": extract_harmonic_peak(freqs, amps, F_2P),
                    "A_3p": extract_harmonic_peak(freqs, amps, F_3P),
                    "is_lockin": (f_dom < 0.85 * F_1P),
                })

    df = pd.DataFrame(records)

    if not df.empty:
        df["A_rotor_max"] = df[["A_1p", "A_2p", "A_3p"]].max(axis=1)
        fx_cases = df[df["channel"] == "Fx"].set_index("case_name")
        fx_r = (fx_cases["A_fex"] / fx_cases["A_rotor_max"].replace(0, np.nan)).to_dict()
        df["R_run"] = df["case_name"].map(fx_r)
        df["is_dominant"] = df["R_run"] >= 1.0
    return df


# ==============================================================================
# 4. PLOTTING ROUTINES
# ==============================================================================
def generate_dominance_and_scaling_plots(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    df = df[df["epsilon"] <= 0.35].copy()

    df["A_rotor_max"] = df[["A_1p", "A_2p", "A_3p"]].max(axis=1)
    df["R_channel"] = df["A_fex"] / df["A_rotor_max"].replace(0, np.nan)
    df["is_dominant"] = df["R_run"] >= 1.0

    fig1, (ax1_fx, ax1_mx) = plt.subplots(1, 2, figsize=(11.0, 4.5), layout="constrained")

    for ch, ax in [("Fx", ax1_fx), ("Mx", ax1_mx)]:
        sub = df[df["channel"] == ch]
        sub_low = sub[~sub["is_dominant"]]
        dom_surge = sub[sub["is_dominant"] & (sub["motion"] == "surge")]
        dom_pitch = sub[sub["is_dominant"] & (sub["motion"] == "pitch")]

        ax.scatter(sub_low["epsilon"] * 100, sub_low["R_channel"],
                   color="#FF0000", marker="x", s=55, linewidth=1.5, zorder=4,
                   label=r"$\mathcal{R}_{F_x} < 1.0$")
        ax.scatter(dom_surge["epsilon"] * 100, dom_surge["R_channel"],
                   color="#0000FF", marker="o", s=45, zorder=5,
                   label=r"$x$: $\mathcal{R}_{F_x} \geq 1.0$")
        ax.scatter(dom_pitch["epsilon"] * 100, dom_pitch["R_channel"],
                   color="#0000FF", marker="s", s=45, zorder=5,
                   label=r"$\theta_y$: $\mathcal{R}_{F_x} \geq 1.0$")

        ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0, zorder=2,
                   label=r"Parity Threshold ($\mathcal{R} = 1.0$)")

        ch_name = "Thrust $F_x$" if ch == "Fx" else "Torque $M_x$"
        ax.set_title(f"{ch_name}", weight=600)
        ax.set_xlabel(r"$\epsilon = V_\mathrm{hub} / U_\infty$ [%]")
        ax.set_ylabel(rf"$\mathcal{{R}}_{{{ch}}} = \mathcal{{A}}_{{{ch}}}(f_\mathrm{{ex}}) / \max\left(\mathcal{{A}}_{{{ch}}}(f_{{1\mathrm{{P}}}}), \mathcal{{A}}_{{{ch}}}(f_{{2\mathrm{{P}}}}), \mathcal{{A}}_{{{ch}}}(f_{{3\mathrm{{P}}}})\right)$ [-]")
        ax.set_xlim(0.0, 25.0)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper left", framealpha=0.9)

    fig1.suptitle(r"Dominance Ratio $\mathcal{R}$ vs. Kinematic Velocity Ratio $\epsilon$", weight=600)
    fig1_path = output_dir / "Rejection_diagnostic.pdf"
    fig1.savefig(fig1_path, format="pdf", bbox_inches="tight")
    print(f"[OK] Figure 1 saved to -> {fig1_path.resolve()}")

    fig2, (ax2_fx, ax2_mx) = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")

    for ch, unit, ax in [("Fx", "N", ax2_fx), ("Mx", "Nm", ax2_mx)]:
        sub = df[df["channel"] == ch].copy()

        dom_surge = sub[sub["is_dominant"] & (sub["motion"] == "surge")]
        dom_pitch = sub[sub["is_dominant"] & (sub["motion"] == "pitch")]
        low_surge = sub[(~sub["is_dominant"]) & (sub["motion"] == "surge")]
        low_pitch = sub[(~sub["is_dominant"]) & (sub["motion"] == "pitch")]

        for _, row in sub.iterrows():
            ax.plot([row["epsilon"] * 100, row["epsilon"] * 100],
                    [row["A_fex"], row["A_rotor_max"]],
                    color="gray", linestyle=":", linewidth=0.7, alpha=0.5, zorder=2)

        ax.scatter(sub["epsilon"] * 100, sub["A_rotor_max"],
                   facecolors="none", edgecolors="orange", marker="D", s=12, linewidth=1, zorder=3,
                   label=rf"$\max\left(\mathcal{{A}}_{{{ch}}}(f_{{1\mathrm{{P}}}}), \mathcal{{A}}_{{{ch}}}(f_{{2\mathrm{{P}}}}), \mathcal{{A}}_{{{ch}}}(f_{{3\mathrm{{P}}}})\right)$")

        ax.scatter(dom_surge["epsilon"] * 100, dom_surge["A_fex"],
                   color="#0000FF", marker="o", s=45, zorder=5,
                   label=rf"$x$ ($\mathcal{{R}}_{{F_x}} \geq 1.0$)")
        ax.scatter(dom_pitch["epsilon"] * 100, dom_pitch["A_fex"],
                   color="#0000FF", marker="s", s=42, zorder=5,
                   label=rf"$\theta_y$ ($\mathcal{{R}}_{{F_x}} \geq 1.0$)")

        ax.scatter(low_surge["epsilon"] * 100, low_surge["A_fex"],
                   color="#FF0000", marker="o", s=45, zorder=4, alpha=0.85,
                   label=rf"$x$ ($\mathcal{{R}}_{{F_x}} < 1.0$)")
        ax.scatter(low_pitch["epsilon"] * 100, low_pitch["A_fex"],
                   color="#FF0000", marker="s", s=42, zorder=4, alpha=0.85,
                   label=rf"$\theta_y$ ($\mathcal{{R}}_{{F_x}} < 1.0$)")

        fit_pts = sub[sub["is_dominant"]]
        if len(fit_pts) >= 3:
            eps_vals = fit_pts["epsilon"].values
            y_vals = fit_pts["A_fex"].values
            s_lin = np.linalg.lstsq(eps_vals[:, np.newaxis], y_vals, rcond=None)[0][0]
            eps_line = np.linspace(0.0, 0.25, 100)
            ax.plot(eps_line * 100, s_lin * eps_line,
                    color="#0000FF", linestyle="--", linewidth=1.2, zorder=3,
                    label=rf"Linear: $S_1 = {s_lin:.1f}\,\mathrm{{{unit}}}$")

        ch_name = "Thrust $F_x$" if ch == "Fx" else "Torque $M_x$"
        ax.set_title(f"{ch_name} (Kinematic Envelope)", weight=600)
        ax.set_xlabel(r"$\epsilon = V_\mathrm{hub} / U_\infty$ [%]")
        ax.set_ylabel(rf"$\mathcal{{A}}_{{{ch}}}(f_\mathrm{{ex}})$ [{unit}]")
        ax.set_xlim(0.0, 25.0)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper left", framealpha=0.9)

    fig2.suptitle(r"Unified Aerodynamic Scaling: Linear Relative Velocity Fits", weight=600)
    fig2_path = output_dir / "Clean_retained_scaling.pdf"
    fig2.savefig(fig2_path, format="pdf", bbox_inches="tight")
    print(f"[OK] Figure 2 saved to -> {fig2_path.resolve()}")

def generate_reduced_frequency_plot(df: pd.DataFrame, output_dir: Path):
    sub = df[df["is_dominant"] & (df["channel"] == "Fx")].copy()
    if sub.empty:
        return

    sub["S_eff"] = sub["A_fex"] / sub["epsilon"]

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(11.0, 4.5), layout="constrained")

    for motion, marker, col in [("surge", "o", "#0000FF"), ("pitch", "s", "#1F77B4")]:
        m_pts = sub[sub["motion"] == motion]
        ax3a.scatter(m_pts["f_r"], m_pts["S_eff"], color=col, marker=marker, s=48, zorder=4,
                     label=rf"{motion.capitalize()} ($F_x$, $\mathcal{{R}}_{{F_x}} \geq 1.0$)")
        ax3b.scatter(m_pts["f_r"], m_pts["R_run"], color=col, marker=marker, s=48, zorder=4,
                     label=rf"{motion.capitalize()} ($\mathcal{{R}}_{{F_x}} \geq 1.0$)")

    fr_unique = np.sort(sub["f_r"].unique())
    s_means = [sub[sub["f_r"] == fr]["S_eff"].mean() for fr in fr_unique]
    ax3a.plot(fr_unique, s_means, color="black", linestyle="--", linewidth=1.1, zorder=3,
              label=r"Mean Sensitivity $\bar{S}(f_r)$")

    ax3a.set_title(r"Effective Sensitivity $S_\mathrm{eff}$ vs. Reduced Frequency", weight=600)
    ax3a.set_xlabel(r"Reduced Frequency $f_r = f_\mathrm{ex} D / U_\infty$ [-]")
    ax3a.set_ylabel(r"Effective Slope $S_\mathrm{eff} = \mathcal{A}_{F_x}(f_\mathrm{ex}) / \epsilon$ [N]")
    ax3a.grid(True, linestyle=":", alpha=0.4)
    ax3a.legend(loc="best")

    ax3b.axhline(1.0, color="black", linestyle=":", linewidth=1.1, label=r"Parity ($\mathcal{R}_{F_x} = 1.0$)")
    ax3b.set_title(r"Thrust Dominance Ratio $\mathcal{R}_{F_x}$ vs. Reduced Frequency", weight=600)
    ax3b.set_xlabel(r"Reduced Frequency $f_r = f_\mathrm{ex} D / U_\infty$ [-]")
    ax3b.set_ylabel(r"$\mathcal{R}_{F_x} = \mathcal{A}_{F_x}(f_\mathrm{ex}) / \max(\mathcal{A}(f_\mathrm{rotor}))$ [-]")
    ax3b.grid(True, linestyle=":", alpha=0.4)
    ax3b.legend(loc="best")

    fig3.suptitle(r"Unsteady Aerodynamic Damping Dependency on Reduced Frequency $f_r$", weight=600)
    fig3_path = output_dir / "Reduced_frequency_diagnostics.pdf"
    fig3.savefig(fig3_path, format="pdf", bbox_inches="tight")
    print(f"[OK] Figure 3 saved to -> {fig3_path.resolve()}")

# ==============================================================================
# 5. ENTRY POINT & INVENTORY GENERATION
# ==============================================================================
def main():
    print("=" * 80)
    print("NETTUNO EXPERIMENT 1 UNIFIED EXTRACTION & SCALING DIAGNOSTICS")
    print(f"Active flags: {DATA_FLAGS}")
    print("=" * 80)

    df = process_all_runs()
    if df.empty:
        print("[!] No records parsed. Check DATA_FLAGS and folder paths under motion_data.")
        return

    generate_dominance_and_scaling_plots(df, OUTPUT_DIR)
    generate_reduced_frequency_plot(df, OUTPUT_DIR)

    csv_export_path = OUTPUT_DIR / "valid_runs_index.csv"
    df.to_csv(csv_export_path, index=False)

    dom_unique = df[df["is_dominant"]]["case_name"].unique()
    total_unique = df["case_name"].unique()

    print("\n" + "=" * 80)
    print(f"SUMMARY: {len(dom_unique)} / {len(total_unique)} physical test cases have R_Fx >= 1.0 "
          f"({len(dom_unique)/len(total_unique)*100:.1f}%)")
    print(f"Total processed channel records: {len(df)}")
    print(f"Full inventory saved to -> {csv_export_path.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()