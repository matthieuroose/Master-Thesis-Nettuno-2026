from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

EXPERIMENT_ROOT = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Experiments\Experiment 1"
)
# Only the three requested datasets
IMPORT_FLAGS = {
    "surge_data": True,
    "pitch_data": False,
    "surge_bladepitch_data": False,
}

DATASET_CANDIDATES = {
    "surge_data": [
        Path("surge_data"),
        Path("motion_data") / "surge_data",
        Path("surge") / "surge_data",
    ],
    "pitch_data": [
        Path("pitch_data"),
        Path("motion_data") / "pitch_data",
        Path("pitch") / "pitch_data",
    ],
    "surge_bladepitch_data": [
        Path("surge_bladepitch_data"),
        Path("motion_data") / "surge_bladepitch_data",
        Path("surge_bladepitch") / "surge_bladepitch_data",
    ],
}

EXCLUDE_PHASE_OFFSET = False
EXCLUDE_ZERO_AMP = True
MAX_SURGE_AMP_M = 0.10
MAX_PITCH_AMP_DEG = 10.0

FILTER_CUTOFF = 20.0
FILTER_ORDER = 2

from pathlib import Path
import inspect

# Base directory where all thesis plot folders should be saved:
# C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering\
# Master's Thesis - Data-Driven Modelling Nettuno\Plots\<calling_script_name>
THESIS_PLOTS_ROOT = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Plots"
)


def get_script_plot_dir(script_file: str | Path | None = None, create: bool = True) -> Path:
    """
    Returns the plot output folder named after the calling Python script:
        .../Master's Thesis - Data-Driven Modelling Nettuno/Plots/<script_stem>

    Pass `__file__` from the calling script if needed; otherwise it detects
    the first frame outside `nettuno_io.py` automatically.
    """
    if script_file is not None:
        caller_stem = Path(script_file).stem
    else:
        caller_stem = "nettuno_plots"
        this_file = Path(__file__).resolve()
        for frame_info in inspect.stack()[1:]:
            frame_path = Path(frame_info.filename).resolve()
            if frame_path != this_file:
                caller_stem = frame_path.stem
                break

    out_dir = THESIS_PLOTS_ROOT / caller_stem
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

def get_output_dir(subfolder: str = "analysis") -> Path:
    active = "_".join([k.replace("_data", "") for k, v in IMPORT_FLAGS.items() if v]) or "none"
    out = EXPERIMENT_ROOT / "outputs" / f"{active}_{subfolder}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_dataset_dirs(
    root: Path = EXPERIMENT_ROOT,
    flags: dict[str, bool] = IMPORT_FLAGS,
    candidates_map: dict[str, list[Path]] = DATASET_CANDIDATES,
) -> dict[str, Path]:
    resolved = {}
    for key, enabled in flags.items():
        if not enabled:
            continue
        matched = next((root / rel for rel in candidates_map.get(key, []) if (root / rel).is_dir()), None)
        if matched is not None:
            resolved[key] = matched
        else:
            print(f"[Warning] Enabled dataset '{key}' not found under '{root}'.")
    return resolved


def parse_case(file_path: Path, dataset_key: str = "") -> dict:
    stem = file_path.stem
    freq_match = re.search(r"F(\d+d\d+)", stem)
    amp_match = re.search(r"A(\d+d\d+)", stem)
    php_match = re.search(r"php([+-]?\d+)", stem)

    prefix = stem.split("_")[0].lower()
    if dataset_key == "surge_bladepitch_data" or php_match is not None or "bladepitch" in stem.lower():
        motion = "surge_bladepitch"
    else:
        motion = prefix if prefix in {"surge", "pitch"} else dataset_key.replace("_data", "")

    return {
        "path": file_path,
        "dataset": dataset_key,
        "name": stem,
        "motion": motion,
        "frequency": float(freq_match.group(1).replace("d", ".")) if freq_match else None,
        "amplitude": float(amp_match.group(1).replace("d", ".")) if amp_match else None,
        "php": int(php_match.group(1)) if php_match else None,
    }


def load_selected_runs(flags: dict[str, bool] = IMPORT_FLAGS) -> list[dict]:
    dirs = resolve_dataset_dirs(EXPERIMENT_ROOT, flags, DATASET_CANDIDATES)
    runs = []
    for key, folder in dirs.items():
        for csv_path in sorted(folder.glob("*.csv")):
            meta = parse_case(csv_path, key)
            if EXCLUDE_PHASE_OFFSET and meta["php"] is not None:
                continue
            if meta["amplitude"] is None:
                continue
            if EXCLUDE_ZERO_AMP and meta["amplitude"] <= 0.0:
                continue
            if meta["motion"] in {"surge", "surge_bladepitch"} and meta["amplitude"] > MAX_SURGE_AMP_M:
                continue
            if meta["motion"] == "pitch" and meta["amplitude"] > MAX_PITCH_AMP_DEG:
                continue
            runs.append(meta)
    return runs


def load_run_dataframe(meta: dict) -> pd.DataFrame:
    sample = pd.read_csv(meta["path"], nrows=1, header=None)
    if sample.shape[1] >= 9:
        col_names = ["time", "displacement", "pitch_sp", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    else:
        col_names = ["time", "displacement", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    return pd.read_csv(meta["path"], names=col_names, header=None)


def filter_signal(signal: np.ndarray, fs: float, cutoff: float = FILTER_CUTOFF, order: int = FILTER_ORDER) -> np.ndarray:
    nyq = 0.5 * fs
    normal_cutoff = min(cutoff / nyq, 0.99)
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    dc_offset = np.mean(signal)
    return filtfilt(b, a, signal - dc_offset) + dc_offset


def compute_fft(time: np.ndarray, signal: np.ndarray, max_freq: float = FILTER_CUTOFF):
    dt = float(np.median(np.diff(time)))
    n_samples = len(signal)
    detrended = signal - np.mean(signal)
    freqs = np.fft.rfftfreq(n_samples, d=dt)
    amps = (2.0 / n_samples) * np.abs(np.fft.rfft(detrended))
    mask = (freqs >= 0.05) & (freqs <= max_freq)
    return freqs[mask], amps[mask]