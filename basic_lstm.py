"""
NETTUNO Experiment 1: Square-One Surge LSTM (Full-Sequence Target, 1 Output: Fx / C_T)
FLOW Research Group - VUB / ULB (BRUFACE)

Author : Matthieu Roose
GitHub : http://github.com/matthieuroose

Pipeline overview:
- Inputs : [xi(t), epsilon(t)] + optional sin(2*pi*f_e*t) excitation clock
- Target : Full-sequence zero-mean C_T(t) of shape (N_sub, SEQ_LEN, 1) from Fx
- Option : Zero-leakage learnable rotor clock (NO My input; shared f_1P + per-run phi_0_r)
           y_hat(t) = y_kin + sum_{k in H} [(a_k0 + da_k)*sin(k*psi) + (b_k0 + db_k)*cos(k*psi)]
- Modes  : "single" (1-run sanity), "two_train_one_test" (2 train -> 1 test), or "multi"
- Outputs: rollout (start + post-warmup window), convergence, input check, spectrum, before/after
"""

__author__ = "Matthieu Roose"
__url__ = "https://github.com/matthieuroose/Master-Thesis-Nettuno-2026"

# %% 1. Imports & Helper Setup
# ==============================================================================
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from dataclasses import dataclass
from pathlib import Path
import random
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

STYLE_HELPER_DIR = Path(r"C:\Users\matth\Documents\5. Python and Matlab\Python Helpers")
IO_HELPER_DIR = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Masters-Thesis-Nettuno-2026"
)
EXPERIMENT_1_ROOT = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Experiments\Experiment 1"
)

for _helper_dir in (STYLE_HELPER_DIR, IO_HELPER_DIR):
    if str(_helper_dir) not in sys.path:
        sys.path.insert(0, str(_helper_dir))

from nettuno_io import get_script_plot_dir
from style_template import set_plot_style


# %% 2. User Settings (Edit Only Here)
# ==============================================================================
@dataclass
class Config:
    # --- Reproducibility & execution ---
    seed: int = 42
    device_override: str | None = None      # None -> auto ("cuda" if available else "cpu")
    force_retrain: bool = True
    save_models: bool = True
    reload_best_checkpoint: bool = False    # True: best Val MSE (model+clock); False: final epoch
    save_plots: bool = True
    show_plots: bool = True

    # --- Plot toggles ---
    plot_rollout: bool = True
    plot_convergence: bool = True
    plot_input_check: bool = True
    plot_result_spectrum: bool = True
    plot_before_after_diag: bool = True

    # --- Train / val / test mode ---
    # "single"             : train & evaluate on ONE run
    # "two_train_one_test" : train on 2 runs, evaluate on 1 held-out run
    # "multi"              : train on all screened runs except 1 held-out run
    mode: str = "two_train_one_test"
    single_run_name: str | None = None
    train_run_names: tuple[str, ...] | None = ("surge_F1d0_A0d032", "surge_F1d0_A0d048")
    test_run_name: str | None = None        # e.g. "surge_F1d0_A0d016", or None to auto-pick
    train_val_run_split: float = 0.85       # Used in "two_train_one_test"
    split_ratio: float = 0.80               # Used in "multi"
    test_selection: str = "middle"          # "middle" or "last" (used in "multi")

    # --- Optional excitation sine & zero-leakage rotor clock ---
    include_excitation_sine: bool = False
    early_split_sec: float = 1.5

    include_rotor_clock: bool = True
    rotor_harmonics: tuple[int, ...] = (1, 2, 3)
    global_shared_f1p: bool = True          # Set False if mixing ~3.904 Hz & ~3.919 Hz sessions
    clock_f1p_search_band: tuple[float, float] = (3.75, 4.10)
    clock_lr_phi: float = 1e-2
    clock_lr_f1p: float = 5e-5
    rot_base_lr: float = 1e-2
    test_phase_lock_sec: float = 5.0        # Strictly causal warm-up for 1-scalar phi_0_test lock

    # --- Post-warmup evaluation window ---
    use_fixed_warmup_window: bool = True
    fixed_warmup_sec: float = 5.0
    enable_adaptive_steady_window: bool = True
    steady_smooth_sec: float = 0.50
    steady_hold_sec: float = 0.50
    steady_err_frac_of_range: float = 0.12
    post_warmup_window_sec: float = 5.0

    # --- Run screening on epsilon = V_hub / U_inf ---
    include_all_runs: bool = False
    min_epsilon: float | None = None
    max_epsilon: float | None = 0.35

    # --- Filtering & post-filter decimation ---
    filter_type: str = "savgol"             # "savgol" or "butterworth"
    filter_cutoff: float = 20.0             # [Hz]
    filter_order: int = 2
    sg_polyorder: int = 3
    enable_decimate: bool = True
    target_fs: float = 100.0                # [Hz] (dt = 0.01 s)

    # --- Sequence windowing ---
    seq_len: int = 500                      # 500 samples @ 100 Hz = 5.0 s
    stride: int = 1
    seq_tran_skip: int = 10                 # Steps skipped in training/val loss per window
    rollout_warmup_skip: int = 10           # Steps skipped when averaging overlapping windows

    # --- Plot settings ---
    plot_duration_sec: float = 5.0
    diag_zoom_window: tuple[float, float] | None = (0.0, 5.0)
    before_after_zoom_sec: float = 5.0
    max_spectrum_freq: float = 25.0
    rotor_rpm: float = 240.0                # Fallback reference if rotor clock is OFF

    # --- LSTM architecture ---
    output_dim: int = 1
    num_layers: int = 2
    hidden_dim: int = 64
    dense1_dim: int = 32
    dropout: float = 0.05

    # --- Training & evaluation ---
    epochs: int = 1000
    batch_size: int = 256
    learning_rate: float = 1e-3
    lr_factor: float = 0.8
    lr_patience: int = 8
    min_lr: float = 1e-6
    grad_clip: float = 1.0
    eval_chunk_size: int = 128

    # --- 1:75 DTU 10MW wind-tunnel constants ---
    d_rotor: float = 2.381
    u_inf: float = 3.90
    rho_air: float = 1.225

    @property
    def input_dim(self) -> int:
        return 3 if self.include_excitation_sine else 2

    @property
    def r_rotor(self) -> float:
        return self.d_rotor / 2.0

    @property
    def a_rotor(self) -> float:
        return float(np.pi * (self.r_rotor ** 2))

    @property
    def q_dyn_thrust(self) -> float:
        return 0.5 * self.rho_air * self.a_rotor * (self.u_inf ** 2)

    def validate(self) -> None:
        if self.mode not in ("single", "two_train_one_test", "multi"):
            raise ValueError(f"Invalid mode '{self.mode}'. Use 'single', 'two_train_one_test', or 'multi'.")
        if self.filter_type.lower() not in ("butterworth", "savgol"):
            raise ValueError(f"Invalid filter_type '{self.filter_type}'. Use 'butterworth' or 'savgol'.")
        if self.test_selection not in ("middle", "last"):
            raise ValueError(f"Invalid test_selection '{self.test_selection}'. Use 'middle' or 'last'.")
        if not (0.0 < self.train_val_run_split < 1.0) or not (0.0 < self.split_ratio < 1.0):
            raise ValueError("train_val_run_split and split_ratio must both be between 0 and 1.")
        if self.train_run_names is not None:
            names = [n for n in self.train_run_names if n is not None]
            if len(names) not in (0, 2):
                raise ValueError("train_run_names must contain 2 run names, or be None / (None, None) for auto-pick.")
        if self.reload_best_checkpoint and not self.save_models:
            print("[!] Warning: reload_best_checkpoint=True has no effect when save_models=False.")


CFG = Config()


# %% 3. Data Containers & Runtime Helpers
# ==============================================================================
@dataclass
class LoadedRun:
    meta: dict
    time: np.ndarray
    t_rel: np.ndarray
    dt: float
    inputs: np.ndarray
    targets: np.ndarray
    run_id: int = 0


@dataclass
class SplitData:
    full_train_runs: list[LoadedRun]
    train_runs: list[LoadedRun]
    val_runs: list[LoadedRun]
    test_case: dict


@dataclass
class NormStats:
    mean_x: np.ndarray
    std_x: np.ndarray
    mean_y: np.ndarray
    std_y: np.ndarray

    def scale_x(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_x) / self.std_x

    def scale_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean_y) / self.std_y

    def unscale_fx(self, y_norm: np.ndarray, q_dyn_thrust: float) -> np.ndarray:
        return (y_norm * self.std_y[0] + self.mean_y[0]) * q_dyn_thrust


@dataclass
class RolloutResult:
    name: str
    dt: float
    true_fx: np.ndarray
    pred_fx: np.ndarray
    nrmse: float
    early_nrmse: float
    late_nrmse: float


class SubsequenceDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, r: torch.Tensor):
        self.x = x
        self.y = y
        self.t = t
        self.r = r

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx], self.t[idx], self.r[idx]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(device_override: str | None) -> torch.device:
    if device_override is not None:
        return torch.device(device_override)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_surge_dir(experiment_root: Path = EXPERIMENT_1_ROOT) -> Path:
    for candidate in (
        experiment_root / "surge_data",
        experiment_root / "motion_data" / "surge_data",
        experiment_root / "surge" / "surge_data",
    ):
        if candidate.is_dir():
            return candidate
    return experiment_root / "surge_data"


def build_output_paths(script_file: str, cfg: Config) -> tuple[Path, Path, Path]:
    """Builds compact Windows MAX_PATH-safe output & checkpoint paths."""
    if cfg.mode == "single":
        mode_tag = "1r"
    elif cfg.mode == "two_train_one_test":
        mode_tag = "2t1"
    else:
        mode_tag = cfg.test_selection[:3]

    eps_tag = "all" if cfg.include_all_runs else f"e{cfg.min_epsilon or 0:g}-{cfg.max_epsilon or 'inf'}"
    fs_tag = f"f{int(round(cfg.target_fs))}" if cfg.enable_decimate else "fr"
    filt_tag = "sg" if cfg.filter_type.lower() == "savgol" else "bw"
    sin_tag = "sin" if cfg.include_excitation_sine else "ns"
    clk_tag = "ck" if cfg.include_rotor_clock else "nc"
    win_tag = f"w{cfg.fixed_warmup_sec:g}" if cfg.use_fixed_warmup_window else "wa"
    test_tag = (cfg.test_run_name or "auto").replace("surge_", "")

    run_tag = (
        f"{fs_tag}_q{cfg.seq_len}_s{cfg.stride}_{filt_tag}_"
        f"{cfg.num_layers}L_{sin_tag}_{clk_tag}_{win_tag}_{mode_tag}_{eps_tag}_{test_tag}"
    )
    out_dir = get_script_plot_dir(script_file) / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    return (
        out_dir,
        out_dir / "best_surge_fx_fullseq_lstm.pt",
        out_dir / "training_history_fullseq.pt",
    )


# %% 4. Signal Processing, Dataset Discovery & Windowing
# ==============================================================================
def filter_signal_zero_phase(sig: np.ndarray, fs: float, cutoff: float, order: int) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, min(cutoff / nyq, 0.99), btype="low", analog=False)
    dc = np.mean(sig)
    return filtfilt(b, a, sig - dc) + dc


def compute_discrete_fft_amplitude(sig: np.ndarray, dt: float, max_freq: float) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(sig, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return np.array([]), np.array([])
    detrended = arr - np.mean(arr)
    freqs = np.fft.rfftfreq(n, d=dt)
    amps = (2.0 / n) * np.abs(np.fft.rfft(detrended))
    mask = (freqs >= 0.05) & (freqs <= min(max_freq, 0.5 / dt))
    return freqs[mask], amps[mask]


def parse_case(file_path: Path, u_inf: float) -> dict:
    stem = file_path.stem
    freq_match = re.search(r"F(\d+d\d+)", stem)
    amp_match = re.search(r"A(\d+d\d+)", stem)
    php_match = re.search(r"php([+-]?\d+)", stem)
    motion = stem.split("_")[0].lower()
    freq = float(freq_match.group(1).replace("d", ".")) if freq_match else None
    amp = float(amp_match.group(1).replace("d", ".")) if amp_match else None
    epsilon = float((2.0 * np.pi * freq * amp) / u_inf) if (freq is not None and amp is not None and motion == "surge") else None
    return {
        "path": file_path,
        "name": stem,
        "motion": motion,
        "frequency": freq,
        "amplitude": amp,
        "php": int(php_match.group(1)) if php_match else None,
        "epsilon": epsilon,
    }


def discover_surge_cases(data_dir: Path, cfg: Config) -> list[dict]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Surge data folder not found: {data_dir}")

    cases = []
    for path in sorted(data_dir.glob("*.csv")):
        meta = parse_case(path, u_inf=cfg.u_inf)
        if meta["motion"] != "surge" or meta["php"] is not None or meta["epsilon"] is None:
            continue
        eps = meta["epsilon"]
        if not cfg.include_all_runs:
            if cfg.min_epsilon is not None and eps < cfg.min_epsilon:
                continue
            if cfg.max_epsilon is not None and eps > cfg.max_epsilon:
                continue
        cases.append(meta)

    if not cases:
        raise ValueError("No surge runs found after screening.")
    return cases


def _select_case_by_name(cases: list[dict], requested_name: str, label: str) -> dict:
    for case in cases:
        if case["name"] == requested_name:
            return case
    available = [c["name"] for c in cases]
    raise ValueError(f"{label} '{requested_name}' not found. Available: {available}")


def select_train_and_test_cases(surge_cases: list[dict], cfg: Config) -> tuple[list[dict], dict]:
    if cfg.mode == "single":
        chosen = (
            _select_case_by_name(surge_cases, cfg.single_run_name, "single_run_name")
            if cfg.single_run_name is not None
            else surge_cases[0]
        )
        return [chosen], chosen

    if cfg.mode == "two_train_one_test":
        if len(surge_cases) < 3:
            raise ValueError(f"Need at least 3 screened surge runs for 'two_train_one_test', got {len(surge_cases)}.")
        explicit = [n for n in (cfg.train_run_names or ()) if n is not None]
        if len(explicit) == 2:
            train_cases = [
                _select_case_by_name(surge_cases, explicit[0], "train_run_names[0]"),
                _select_case_by_name(surge_cases, explicit[1], "train_run_names[1]"),
            ]
            if train_cases[0]["name"] == train_cases[1]["name"]:
                raise ValueError("train_run_names must contain two distinct runs.")
            used = {c["name"] for c in train_cases}
            remaining = [c for c in surge_cases if c["name"] not in used]
            if not remaining:
                raise ValueError("No remaining surge run available for testing.")
            test_case = (
                _select_case_by_name(remaining, cfg.test_run_name, "test_run_name")
                if cfg.test_run_name is not None
                else remaining[-1]
            )
            return train_cases, test_case

        if cfg.test_run_name is not None:
            test_case = _select_case_by_name(surge_cases, cfg.test_run_name, "test_run_name")
            remaining = [c for c in surge_cases if c["name"] != test_case["name"]]
            return [remaining[0], remaining[-1]], test_case

        train_cases = [surge_cases[0], surge_cases[len(surge_cases) // 2]]
        used = {c["name"] for c in train_cases}
        test_case = next(c for c in reversed(surge_cases) if c["name"] not in used)
        return train_cases, test_case

    # mode == "multi"
    if len(surge_cases) < 2:
        raise ValueError("Need at least 2 surge runs for 'multi' mode.")
    test_idx = len(surge_cases) // 2 if cfg.test_selection == "middle" else len(surge_cases) - 1
    return [c for i, c in enumerate(surge_cases) if i != test_idx], surge_cases[test_idx]


def load_surge_run(
    case_meta: dict,
    cfg: Config,
    apply_filter: bool = True,
    decimate_to_target: bool | None = None,
    run_id: int = 0,
) -> LoadedRun:
    col_names = ["time", "displacement", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    df = pd.read_csv(case_meta["path"], names=col_names, header=None)

    time_arr = df["time"].to_numpy(dtype=np.float32)
    dt = float(np.median(np.diff(time_arr)))
    fs = 1.0 / dt
    raw_disp = df["displacement"].to_numpy(dtype=np.float32)
    fx = df["Fx"].to_numpy(dtype=np.float32)

    if apply_filter:
        if cfg.filter_type.lower() == "butterworth":
            disp_filt = filter_signal_zero_phase(raw_disp, fs, cfg.filter_cutoff, cfg.filter_order)
            disp_vel = np.gradient(disp_filt, dt)
            fx = filter_signal_zero_phase(fx, fs, cfg.filter_cutoff, cfg.filter_order)
        else:
            calc_win = int(np.round(((cfg.sg_polyorder + 1) * fs) / (2.0 * np.pi * cfg.filter_cutoff)))
            win_len = calc_win if calc_win % 2 != 0 else calc_win + 1
            min_odd = cfg.sg_polyorder + 2 if (cfg.sg_polyorder + 2) % 2 == 1 else cfg.sg_polyorder + 3
            win_len = max(win_len, min_odd)
            disp_filt = savgol_filter(raw_disp, window_length=win_len, polyorder=cfg.sg_polyorder, deriv=0)
            disp_vel = savgol_filter(raw_disp, window_length=win_len, polyorder=cfg.sg_polyorder, deriv=1, delta=dt)
            fx = savgol_filter(fx, window_length=win_len, polyorder=cfg.sg_polyorder, deriv=0)
    else:
        disp_filt = raw_disp
        disp_vel = np.gradient(raw_disp, dt)

    do_decimate = cfg.enable_decimate if decimate_to_target is None else decimate_to_target
    if do_decimate and cfg.target_fs is not None and fs > cfg.target_fs * 1.05:
        q = max(1, int(round(fs / cfg.target_fs)))
        if q > 1:
            aa_cutoff = min(cfg.filter_cutoff if apply_filter else 0.4 * (fs / q), 0.45 * (fs / q))
            disp_filt = filter_signal_zero_phase(disp_filt, fs, aa_cutoff, order=4)
            disp_vel = filter_signal_zero_phase(disp_vel, fs, aa_cutoff, order=4)
            fx = filter_signal_zero_phase(fx, fs, aa_cutoff, order=4)
            time_arr = time_arr[::q]
            disp_filt = disp_filt[::q]
            disp_vel = disp_vel[::q]
            fx = fx[::q]
            dt = float(np.median(np.diff(time_arr)))

    t_rel = (time_arr - time_arr[0]).astype(np.float32)
    xi = disp_filt / cfg.d_rotor
    epsilon = disp_vel / cfg.u_inf

    if cfg.include_excitation_sine:
        f_e = float(case_meta["frequency"]) if case_meta["frequency"] is not None else 0.0
        sin_fe = np.sin(2.0 * np.pi * f_e * t_rel.astype(np.float64)).astype(np.float32)
        inputs = np.column_stack([xi, epsilon, sin_fe]).astype(np.float32)
    else:
        inputs = np.column_stack([xi, epsilon]).astype(np.float32)

    fx_fluct = fx - np.mean(fx)
    c_t_fluct = (fx_fluct / cfg.q_dyn_thrust).astype(np.float32)[:, None]
    return LoadedRun(meta=case_meta, time=time_arr, t_rel=t_rel, dt=dt, inputs=inputs, targets=c_t_fluct, run_id=run_id)


def _slice_run(run: LoadedRun, start: int | None = None, end: int | None = None) -> LoadedRun:
    sl = slice(start, end)
    return LoadedRun(
        meta=run.meta,
        time=run.time[sl],
        t_rel=run.t_rel[sl],          # Preserves continuous run time across Train -> Val
        dt=run.dt,
        inputs=run.inputs[sl],
        targets=run.targets[sl],
        run_id=run.run_id,
    )


def prepare_splits(train_cases: list[dict], test_case: dict, cfg: Config) -> SplitData:
    full_train_runs = [load_surge_run(case, cfg, apply_filter=True, run_id=i) for i, case in enumerate(train_cases)]
    if cfg.mode == "single":
        return SplitData(full_train_runs=full_train_runs, train_runs=list(full_train_runs), val_runs=list(full_train_runs), test_case=test_case)

    ratio = cfg.train_val_run_split if cfg.mode == "two_train_one_test" else cfg.split_ratio
    train_runs, val_runs = [], []
    for run in full_train_runs:
        split_idx = int(len(run.inputs) * ratio)
        train_runs.append(_slice_run(run, end=split_idx))
        val_runs.append(_slice_run(run, start=split_idx))
    return SplitData(full_train_runs=full_train_runs, train_runs=train_runs, val_runs=val_runs, test_case=test_case)


def compute_norm_stats(train_runs: list[LoadedRun]) -> NormStats:
    x_cat = np.vstack([r.inputs for r in train_runs])
    y_cat = np.vstack([r.targets for r in train_runs])
    return NormStats(
        mean_x=np.mean(x_cat, axis=0),
        std_x=np.std(x_cat, axis=0) + 1e-8,
        mean_y=np.mean(y_cat, axis=0),
        std_y=np.std(y_cat, axis=0) + 1e-8,
    )


def make_windows(
    runs: list[LoadedRun], norm: NormStats, seq_len: int, stride: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, ts, rs = [], [], [], []
    for run in runs:
        xn = norm.scale_x(run.inputs)
        yn = norm.scale_y(run.targets)
        if len(xn) < seq_len:
            continue
        starts = np.arange(0, len(xn) - seq_len + 1, stride)
        idx = starts[:, None] + np.arange(seq_len)
        xs.append(torch.from_numpy(xn[idx]))
        ys.append(torch.from_numpy(yn[idx]))
        ts.append(torch.from_numpy(run.t_rel[idx].astype(np.float32)))
        rs.append(torch.full((len(starts),), int(run.run_id), dtype=torch.long))
    if not xs:
        raise ValueError(f"No windows created: check seq_len={seq_len} against run lengths.")
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ts, dim=0), torch.cat(rs, dim=0)


def estimate_clock_init_from_fx(
    train_runs: list[LoadedRun], search_band: tuple[float, float], harmonics: tuple[int, ...]
) -> tuple[float, list[float], list[float]]:
    """Leak-free multi-harmonic GLRT 1P frequency & phase initializer on train Fx ONLY."""
    prep, t_mids = [], []
    for run in train_runs:
        t = run.t_rel.astype(np.float64)
        tm = 0.5 * (t[0] + t[-1])
        y = run.targets[:, 0].astype(np.float64) - np.mean(run.targets[:, 0])
        w = np.hanning(len(y))
        yw = y * (w / (np.mean(w) + 1e-12))
        prep.append((t - tm, yw, len(y), float(np.var(y)) + 1e-12))
        t_mids.append(float(tm))

    def score_grid(freqs: np.ndarray) -> float:
        best_f, best_s = float(freqs[0]), -1.0
        for f in freqs:
            s = 0.0
            for dtm, yw, n, var_y in prep:
                tot = sum(abs(2.0 * np.mean(yw * np.exp(-1j * 2.0 * np.pi * (h * f) * dtm))) ** 2 for h in harmonics)
                s += n * (tot / var_y)
            if s > best_s:
                best_s, best_f = float(s), float(f)
        return best_f

    f_coarse = score_grid(np.arange(search_band[0], search_band[1], 0.001))
    f_best = score_grid(np.arange(f_coarse - 0.003, f_coarse + 0.003, 0.00005))
    phi_inits = [
        float(np.angle(2.0 * np.mean(yw * np.exp(-1j * 2.0 * np.pi * f_best * dtm))))
        for dtm, yw, _, _ in prep
    ]
    return f_best, t_mids, phi_inits


# %% 5. Model, Training, Phase Lock & Rollout Metrics
# ==============================================================================
class LearnableRotorClock(nn.Module):
    """Constant-frequency rotor clock: psi_r(t) = 2*pi*f_1P*(t - t_mid_r) + phi_0_r."""

    def __init__(
        self,
        num_runs: int,
        t_mids: list[float],
        f_init: float = 3.919,
        phi_inits: list[float] | None = None,
        harmonics: tuple[int, ...] = (1, 2, 3),
        shared_f1p: bool = True,
    ):
        super().__init__()
        self.harmonics = tuple(harmonics)
        self.shared_f1p = shared_f1p
        self.register_buffer("t_mids", torch.tensor(t_mids, dtype=torch.float32))
        self.f_1p = nn.Parameter(
            torch.tensor([float(f_init)], dtype=torch.float32)
            if shared_f1p
            else torch.full((num_runs,), float(f_init), dtype=torch.float32)
        )
        init_p = phi_inits if phi_inits is not None else [0.0] * num_runs
        self.phi_0 = nn.Parameter(torch.tensor(init_p, dtype=torch.float32))

    def forward(
        self,
        t_rel: torch.Tensor,
        run_id: torch.Tensor | None = None,
        fixed_f1p: float | None = None,
        fixed_phi0: float | None = None,
        fixed_tmid: float | None = None,
    ) -> torch.Tensor:
        if fixed_f1p is not None and fixed_phi0 is not None:
            tm = 0.0 if fixed_tmid is None else float(fixed_tmid)
            psi = 2.0 * np.pi * float(fixed_f1p) * (t_rel - tm) + float(fixed_phi0)
        else:
            dt_mid = t_rel - self.t_mids[run_id].unsqueeze(1)
            f = self.f_1p[0] if self.shared_f1p else self.f_1p[run_id].unsqueeze(1)
            psi = 2.0 * np.pi * f * dt_mid + self.phi_0[run_id].unsqueeze(1)

        feats = []
        for h in self.harmonics:
            feats.append(torch.sin(h * psi))
            feats.append(torch.cos(h * psi))
        return torch.stack(feats, dim=-1)


class SurgeThrustFullSeqLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dense1_dim: int,
        output_dim: int,
        dropout: float,
        use_rotor_clock: bool,
        harmonics: tuple[int, ...],
    ):
        super().__init__()
        self.output_dim = output_dim
        self.use_rotor_clock = use_rotor_clock
        self.harmonics = tuple(harmonics)
        n_harm_feats = 2 * len(self.harmonics)

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc1 = nn.Linear(hidden_dim, dense1_dim)
        self.act1 = nn.Tanh()
        self.fc_out = nn.Linear(dense1_dim, output_dim)

        if self.use_rotor_clock:
            # rot_base learns static 1P..HP carrier; fc_rot adds motion-dependent modulation
            self.rot_base = nn.Parameter(torch.zeros(output_dim, n_harm_feats))
            self.fc_rot = nn.Linear(dense1_dim, output_dim * n_harm_feats)
            nn.init.zeros_(self.fc_rot.weight)
            nn.init.zeros_(self.fc_rot.bias)

    def predict_components(self, x: torch.Tensor, states=None):
        seq_out, states = self.lstm(x, states)
        feat = self.act1(self.fc1(seq_out))
        y_kin = self.fc_out(feat)
        if not self.use_rotor_clock:
            return y_kin, None, states
        b, seq_l, _ = feat.shape
        ab_dyn = self.fc_rot(feat).view(b, seq_l, self.output_dim, 2 * len(self.harmonics))
        ab_total = self.rot_base.view(1, 1, self.output_dim, -1) + ab_dyn
        return y_kin, ab_total, states

    def forward(
        self,
        x: torch.Tensor,
        clock: LearnableRotorClock | None = None,
        t_rel: torch.Tensor | None = None,
        run_id: torch.Tensor | None = None,
        use_rotor_branch: bool = True,
        fixed_f1p: float | None = None,
        fixed_phi0: float | None = None,
        fixed_tmid: float | None = None,
        states=None,
    ):
        y_kin, ab_total, states = self.predict_components(x, states=states)
        if self.use_rotor_clock and use_rotor_branch and clock is not None and t_rel is not None:
            basis = clock(t_rel, run_id=run_id, fixed_f1p=fixed_f1p, fixed_phi0=fixed_phi0, fixed_tmid=fixed_tmid)
            y_rot = (ab_total * basis.unsqueeze(2)).sum(dim=-1)
            return y_kin + y_rot, states
        return y_kin, states


def format_clock_state(clock: LearnableRotorClock) -> str:
    f_vals = [round(float(v), 5) for v in clock.f_1p.detach().cpu().tolist()]
    p_vals = [round(float(np.rad2deg(v)), 1) for v in clock.phi_0.detach().cpu().tolist()]
    return f"f_1P={f_vals} Hz | phi_0={p_vals} deg"


def compute_seq_loss(criterion: nn.Module, preds: torch.Tensor, targets: torch.Tensor, tran_skip: int) -> torch.Tensor:
    skip = min(max(tran_skip, 0), preds.size(1) - 1)
    return criterion(preds[:, skip:, :], targets[:, skip:, :])


def predict_chunked(
    model: nn.Module,
    x_cpu: torch.Tensor,
    device: torch.device,
    clock: LearnableRotorClock | None = None,
    t_cpu: torch.Tensor | None = None,
    r_cpu: torch.Tensor | None = None,
    use_rotor_branch: bool = True,
    fixed_f1p: float | None = None,
    fixed_phi0: float | None = None,
    fixed_tmid: float | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    model.eval()
    if clock is not None:
        clock.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    preds = []
    with torch.no_grad():
        for i in range(0, x_cpu.size(0), chunk_size):
            bx = x_cpu[i : i + chunk_size].to(device, non_blocking=True)
            bt = t_cpu[i : i + chunk_size].to(device, non_blocking=True) if t_cpu is not None else None
            br = r_cpu[i : i + chunk_size].to(device, non_blocking=True) if r_cpu is not None else None
            out, _ = model(
                bx, clock=clock, t_rel=bt, run_id=br, use_rotor_branch=use_rotor_branch,
                fixed_f1p=fixed_f1p, fixed_phi0=fixed_phi0, fixed_tmid=fixed_tmid,
            )
            preds.append(out.cpu())
            del bx, bt, br, out
    return torch.cat(preds, dim=0)


def train_or_load_model(
    splits: SplitData,
    norm: NormStats,
    cfg: Config,
    device: torch.device,
    output_dir: Path,
    model_ckpt: Path,
    history_ckpt: Path,
) -> tuple[SurgeThrustFullSeqLSTM, LearnableRotorClock | None, dict]:
    x_tr, y_tr, t_tr, r_tr = make_windows(splits.train_runs, norm, cfg.seq_len, cfg.stride)
    x_va, y_va, t_va, r_va = make_windows(splits.val_runs, norm, cfg.seq_len, cfg.stride)
    train_loader = DataLoader(SubsequenceDataset(x_tr, y_tr, t_tr, r_tr), batch_size=cfg.batch_size, shuffle=True)

    model = SurgeThrustFullSeqLSTM(
        input_dim=cfg.input_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dense1_dim=cfg.dense1_dim,
        output_dim=cfg.output_dim,
        dropout=cfg.dropout,
        use_rotor_clock=cfg.include_rotor_clock,
        harmonics=cfg.rotor_harmonics,
    ).to(device)

    clock = None
    if cfg.include_rotor_clock:
        f_init, t_mids, phi_inits = estimate_clock_init_from_fx(
            splits.train_runs, cfg.clock_f1p_search_band, cfg.rotor_harmonics
        )
        print(
            f"[+] Clock init (train Fx only): f_1P={f_init:.5f} Hz | "
            f"phi_0(deg)={[round(float(np.rad2deg(p)), 1) for p in phi_inits]}"
        )
        clock = LearnableRotorClock(
            num_runs=len(splits.full_train_runs),
            t_mids=t_mids,
            f_init=f_init,
            phi_inits=phi_inits,
            harmonics=cfg.rotor_harmonics,
            shared_f1p=cfg.global_shared_f1p,
        ).to(device)

    def load_saved_checkpoint() -> None:
        ckpt = torch.load(model_ckpt, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if clock is not None and ckpt.get("clock") is not None:
                clock.load_state_dict(ckpt["clock"])
        else:
            model.load_state_dict(ckpt)

    history: dict = {"epoch": [], "train_loss": [], "val_loss": []}
    if model_ckpt.exists() and not cfg.force_retrain:
        load_saved_checkpoint()
        if history_ckpt.exists():
            history = torch.load(history_ckpt, weights_only=False)
        print(f"[+] Loaded checkpoint: {model_ckpt.name} (best ep {history.get('best_epoch', 0)})")
        return model, clock, history

    criterion = nn.MSELoss()
    if clock is not None:
        lstm_params = [p for n, p in model.named_parameters() if n != "rot_base"]
        optimizer = torch.optim.Adam([
            {"params": lstm_params,      "lr": cfg.learning_rate},
            {"params": [model.rot_base], "lr": cfg.rot_base_lr},
            {"params": [clock.phi_0],    "lr": cfg.clock_lr_phi},
            {"params": [clock.f_1p],     "lr": cfg.clock_lr_f1p},
        ])
        all_params = list(model.parameters()) + list(clock.parameters())
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        all_params = list(model.parameters())

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.min_lr
    )

    best_ep, best_val = 0, float("inf")
    for ep in range(1, cfg.epochs + 1):
        model.train()
        if clock is not None:
            clock.train()
        tr_sum = 0.0
        for bx, by, bt, br in train_loader:
            bx, by = bx.to(device), by.to(device)
            bt, br = bt.to(device), br.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds, _ = model(bx, clock=clock, t_rel=bt, run_id=br)
            loss = compute_seq_loss(criterion, preds, by, cfg.seq_tran_skip)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
            optimizer.step()
            tr_sum += loss.item() * bx.size(0)

        tr_loss = tr_sum / len(x_tr)
        va_preds = predict_chunked(
            model, x_va, device, clock=clock, t_cpu=t_va, r_cpu=r_va, chunk_size=cfg.eval_chunk_size
        )
        va_loss = compute_seq_loss(criterion, va_preds, y_va, cfg.seq_tran_skip).item()
        scheduler.step(va_loss)

        history["epoch"].append(ep)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        if va_loss < best_val:
            best_val, best_ep = va_loss, ep
            if cfg.save_models:
                output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"model": model.state_dict(), "clock": clock.state_dict() if clock is not None else None},
                    model_ckpt,
                )

        if ep == 1 or ep % 10 == 0 or ep == cfg.epochs:
            clk_str = f" | {format_clock_state(clock)}" if clock is not None else ""
            print(f"  Epoch [{ep:3d}/{cfg.epochs}] | Train MSE: {tr_loss:.6f} | Val MSE: {va_loss:.6f}{clk_str}")

    history["best_epoch"] = best_ep
    history["best_val_loss"] = best_val
    if cfg.save_models:
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(history, history_ckpt)
        if cfg.reload_best_checkpoint and model_ckpt.exists():
            load_saved_checkpoint()
            print(f"[+] Reloaded best checkpoint (epoch {best_ep}, Val MSE={best_val:.6f}).")
        else:
            print(f"[+] Kept final epoch-{cfg.epochs} weights (best Val MSE={best_val:.6f} @ ep {best_ep}).")
    return model, clock, history


def lock_test_phase_causal(
    model: SurgeThrustFullSeqLSTM,
    clock: LearnableRotorClock,
    inp_scaled: np.ndarray,
    targ_scaled: np.ndarray,
    t_rel: np.ndarray,
    dt: float,
    lock_sec: float,
    device: torch.device,
) -> tuple[float, float, float]:
    """Strictly causal 1-scalar phi_0_test lock on first lock_sec seconds (f_1P & weights frozen)."""
    model.eval()
    clock.eval()
    lock_n = min(len(inp_scaled), max(20, int(round(lock_sec / max(dt, 1e-8)))))
    bx = torch.from_numpy(inp_scaled[:lock_n]).unsqueeze(0).to(device)
    y_true = torch.from_numpy(targ_scaled[:lock_n]).unsqueeze(0).to(device)
    t_lock = torch.from_numpy((t_rel[:lock_n] - t_rel[0]).astype(np.float32)).unsqueeze(0).to(device)
    f_fixed = float(clock.f_1p.mean().item())

    with torch.no_grad():
        y_kin, ab_total, _ = model.predict_components(bx)
        phis = torch.linspace(-np.pi, np.pi, 361, device=device)[:-1]
        psi = 2.0 * np.pi * f_fixed * t_lock + phis.unsqueeze(1)
        feats = []
        for h in clock.harmonics:
            feats.append(torch.sin(h * psi))
            feats.append(torch.cos(h * psi))
        basis = torch.stack(feats, dim=-1)
        y_rot = (ab_total * basis.unsqueeze(2)).sum(dim=-1)
        mse = ((y_kin + y_rot - y_true) ** 2).mean(dim=(1, 2))
        best_phi = float(phis[torch.argmin(mse)].item())
    return f_fixed, best_phi, lock_n * dt


def compute_window_nrmse(true_sub: np.ndarray, pred_sub: np.ndarray) -> float:
    denom = max(float(np.max(true_sub) - np.min(true_sub)), 1e-8)
    return float(np.sqrt(np.mean((true_sub - pred_sub) ** 2)) / denom)


def compute_early_late_nrmse(
    true_fx: np.ndarray, pred_fx: np.ndarray, dt: float, split_sec: float
) -> tuple[float, float]:
    n_early = min(len(true_fx), max(1, int(round(split_sec / max(dt, 1e-8)))))
    denom = max(float(np.max(true_fx) - np.min(true_fx)), 1e-8)
    early = float(np.sqrt(np.mean((true_fx[:n_early] - pred_fx[:n_early]) ** 2))) / denom
    if n_early < len(true_fx):
        late = float(np.sqrt(np.mean((true_fx[n_early:] - pred_fx[n_early:]) ** 2))) / denom
    else:
        late = float("nan")
    return early, late


def find_steady_window_start(
    true_fx: np.ndarray, pred_fx: np.ndarray, dt: float, cfg: Config
) -> tuple[int, int, bool, np.ndarray]:
    n = len(true_fx)
    win_n = min(n, max(1, int(round(cfg.post_warmup_window_sec / max(dt, 1e-8)))))
    smooth_n = min(n, max(1, int(round(cfg.steady_smooth_sec / max(dt, 1e-8)))))
    hold_n = min(n, max(1, int(round(cfg.steady_hold_sec / max(dt, 1e-8)))))

    sq_err = (true_fx.astype(np.float64) - pred_fx.astype(np.float64)) ** 2
    rolling_rmse = np.sqrt(np.convolve(sq_err, np.ones(smooth_n, dtype=np.float64) / smooth_n, mode="same"))
    denom = max(float(np.max(true_fx) - np.min(true_fx)), 1e-8)
    rolling_nrmse = rolling_rmse / denom

    below = rolling_nrmse <= cfg.steady_err_frac_of_range
    run_len = 0
    max_start = max(0, n - win_n)
    for i in range(n):
        run_len = (run_len + 1) if below[i] else 0
        if run_len >= hold_n:
            cand = i - hold_n + 1
            if cand <= max_start:
                return cand, cand + win_n, True, rolling_nrmse

    fallback = max(0, n - win_n)
    return fallback, fallback + win_n, False, rolling_nrmse


def slice_fixed_warmup_window(
    true_fx: np.ndarray, pred_fx: np.ndarray, dt: float, warmup_sec: float, window_sec: float
) -> tuple[int, int, np.ndarray, float]:
    n = len(true_fx)
    win_n = min(n, max(1, int(round(window_sec / max(dt, 1e-8)))))
    start_idx = min(max(0, int(round(warmup_sec / max(dt, 1e-8)))), max(0, n - win_n))
    end_idx = min(n, start_idx + win_n)
    t_win = np.arange(end_idx - start_idx) * dt + (start_idx * dt)
    return start_idx, end_idx, t_win, compute_window_nrmse(true_fx[start_idx:end_idx], pred_fx[start_idx:end_idx])


def rollout_run(
    model: nn.Module,
    run: LoadedRun,
    norm: NormStats,
    cfg: Config,
    device: torch.device,
    clock: LearnableRotorClock | None = None,
    run_id_val: int | None = None,
    use_rotor_branch: bool = True,
    fixed_f1p: float | None = None,
    fixed_phi0: float | None = None,
    fixed_tmid: float | None = None,
) -> RolloutResult | None:
    inp_scaled = norm.scale_x(run.inputs)
    targ_scaled = norm.scale_y(run.targets)
    n_steps = len(inp_scaled)
    if n_steps < cfg.seq_len:
        return None

    skip = min(max(cfg.rollout_warmup_skip, 0), cfg.seq_len - 1)
    starts = np.arange(0, n_steps - cfg.seq_len + 1, max(1, cfg.stride))
    idx_mat = starts[:, None] + np.arange(cfg.seq_len)
    x_seq = torch.from_numpy(inp_scaled[idx_mat])
    t_seq = torch.from_numpy(run.t_rel[idx_mat].astype(np.float32))
    r_seq = torch.full((len(starts),), int(run_id_val), dtype=torch.long) if run_id_val is not None else None

    pred_wins = predict_chunked(
        model, x_seq, device, clock=clock, t_cpu=t_seq, r_cpu=r_seq, use_rotor_branch=use_rotor_branch,
        fixed_f1p=fixed_f1p, fixed_phi0=fixed_phi0, fixed_tmid=fixed_tmid, chunk_size=cfg.eval_chunk_size,
    ).numpy()[:, :, 0]

    sum_preds = np.zeros(n_steps, dtype=np.float64)
    counts = np.zeros(n_steps, dtype=np.float64)
    for w_idx, s in enumerate(starts):
        sum_preds[s + skip : s + cfg.seq_len] += pred_wins[w_idx, skip:]
        counts[s + skip : s + cfg.seq_len] += 1.0

    valid = counts > 0
    pred_norm = (sum_preds[valid] / counts[valid]).astype(np.float32)
    pred_fx = norm.unscale_fx(pred_norm, cfg.q_dyn_thrust)
    true_fx = norm.unscale_fx(targ_scaled[valid, 0], cfg.q_dyn_thrust)
    nrmse = compute_window_nrmse(true_fx, pred_fx)
    early, late = compute_early_late_nrmse(true_fx, pred_fx, run.dt, cfg.early_split_sec)
    return RolloutResult(run.meta["name"], run.dt, true_fx, pred_fx, nrmse, early, late)


# %% 6. Diagnostics & Plotting Helpers
# ==============================================================================
def save_figure(fig: plt.Figure, out_path: Path, label: str, save_plots: bool) -> None:
    if save_plots:
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
        print(f"[+] {label} saved to: {out_path.resolve()}")


def _select_post_warmup_window(
    res: RolloutResult, cfg: Config
) -> tuple[int, int, np.ndarray, float, bool, float]:
    if cfg.use_fixed_warmup_window:
        s, e, t_win, win_nrmse = slice_fixed_warmup_window(
            res.true_fx, res.pred_fx, res.dt, cfg.fixed_warmup_sec, cfg.post_warmup_window_sec
        )
        return s, e, t_win, win_nrmse, True, float("nan")
    if cfg.enable_adaptive_steady_window:
        s, e, locked, roll = find_steady_window_start(res.true_fx, res.pred_fx, res.dt, cfg)
        t_win = np.arange(e - s) * res.dt + (s * res.dt)
        return s, e, t_win, compute_window_nrmse(res.true_fx[s:e], res.pred_fx[s:e]), locked, float(np.max(roll) * 100.0)
    s, e, t_win, win_nrmse = slice_fixed_warmup_window(
        res.true_fx, res.pred_fx, res.dt, warmup_sec=0.0, window_sec=cfg.post_warmup_window_sec
    )
    return s, e, t_win, win_nrmse, False, float("nan")


def plot_convergence_profile(history: dict, out_dir: Path, param_str: str, cfg: Config) -> plt.Figure | None:
    epochs_arr = history.get("epoch", [])
    if not epochs_arr:
        return None

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(epochs_arr, history["train_loss"], color="#0055d4", lw=1.6, label="Train MSE (Full-Seq)")
    if len(history.get("val_loss", [])) == len(epochs_arr):
        ax.plot(epochs_arr, history["val_loss"], color="#d95f02", lw=1.4, linestyle="--", label="Val MSE (Full-Seq)")
    if (best_ep := history.get("best_epoch", 0)) > 0:
        ax.axvline(best_ep, color="0.35", linestyle=":", lw=1.2, label=f"Best ep {best_ep}")

    ax.set_xlabel("Epoch", fontsize=10, weight="normal")
    ax.set_ylabel("Loss (MSE, Normalized $\\Delta C_T$)", fontsize=10, weight="normal")
    ax.set_title(
        f"LSTM Error Convergence Profile ({len(epochs_arr)} Epochs, Stride {cfg.stride}, Seq {cfg.seq_len})",
        fontsize=11, weight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    save_figure(fig, out_dir / f"convergence_{param_str}.pdf", "Convergence plot", cfg.save_plots)
    return fig


def plot_rollout_with_steady_window(
    train_res: RolloutResult, test_res: RolloutResult, out_dir: Path, param_str: str, cfg: Config
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), sharex=False)

    for row, (res, color, role, label_tag) in enumerate((
        (train_res, "blue", "Train", "Train"),
        (test_res, "red", "Test", "Test"),
    )):
        n_full = min(len(res.true_fx), max(1, int(round(cfg.plot_duration_sec / res.dt))))
        t_full = np.arange(n_full) * res.dt
        s, e, t_win, win_nrmse, locked, peak_roll = _select_post_warmup_window(res, cfg)

        ax_left, ax_right = axes[row, 0], axes[row, 1]
        ax_left.plot(t_full, res.true_fx[:n_full], color="black", alpha=0.65, lw=1.0, label="True")
        ax_left.plot(t_full, res.pred_fx[:n_full], color=color, lw=1.0, label=f"Pred (full {res.nrmse * 100:.1f}%)")
        if row == 1 and not cfg.use_fixed_warmup_window and s < n_full:
            ax_left.axvline(s * res.dt, color="darkgreen", linestyle="--", lw=1.2, label="Steady lock")
        ax_left.set_ylabel("$\\Delta F_x$ [N]")
        ax_left.set_title(f"{role} Start (0–{cfg.plot_duration_sec:g}s): {res.name}")
        ax_left.grid(True, linestyle=":", alpha=0.5)
        ax_left.legend(loc="upper right", fontsize=8)

        ax_right.plot(t_win, res.true_fx[s:e], color="black", alpha=0.65, lw=1.0, label="True")
        ax_right.plot(t_win, res.pred_fx[s:e], color=color, lw=1.0, label=f"Pred ({win_nrmse * 100:.1f}%)")
        ax_right.set_title(f"{role} Post-Warmup Window ({s * res.dt:.1f}–{e * res.dt:.1f}s)")
        ax_right.grid(True, linestyle=":", alpha=0.5)
        ax_right.legend(loc="upper right", fontsize=8)

        if row == 1:
            ax_left.set_xlabel("Relative Time [s]")
            ax_right.set_xlabel("Relative Time [s]")

        print(
            f"[Post-Warmup Window] {label_tag:5s} {res.name}: {s * res.dt:.2f}–{e * res.dt:.2f}s | "
            f"win NRMSE={win_nrmse * 100:.2f}% (fixed={cfg.use_fixed_warmup_window}, "
            f"locked={locked}, peak_roll={peak_roll:.1f}%)"
        )

    fig.tight_layout()
    out_path = out_dir / f"rollout_{test_res.name.replace('surge_', '')}_{param_str}.pdf"
    save_figure(fig, out_path, "Rollout plot", cfg.save_plots)
    return fig


def plot_input_channel_check(
    case_name: str,
    raw_run: LoadedRun,
    scaled_inp: np.ndarray,
    out_dir: Path,
    param_str: str,
    cfg: Config,
) -> plt.Figure:
    n_min = min(len(raw_run.t_rel), len(raw_run.inputs), len(scaled_inp))
    t_rel = raw_run.t_rel[:n_min]
    if cfg.diag_zoom_window is not None:
        mask = (t_rel >= cfg.diag_zoom_window[0]) & (t_rel <= cfg.diag_zoom_window[1])
        if not np.any(mask):
            mask = slice(0, n_min)
    else:
        mask = slice(0, n_min)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.2), sharex=True)
    fig.suptitle(f"Input Channel Preprocessing & Scaling Verification ({param_str})", fontsize=11, weight="bold", y=0.98)

    panels = (
        (0, 0, raw_run.inputs[:n_min, 0], "navy",      r"Raw $\xi(t)$ [-]",               f"Raw Input: {case_name}"),
        (0, 1, scaled_inp[:n_min, 0],     "royalblue", r"Standardized $\tilde{\xi}(t)$ [-]", r"Filtered & Standardized $\xi(t)$ ($\mu=0, \sigma=1$)"),
        (1, 0, raw_run.inputs[:n_min, 1], "darkred",   r"Raw $\epsilon(t)$ [-]",          None),
        (1, 1, scaled_inp[:n_min, 1],     "crimson",   r"Standardized $\tilde{\epsilon}(t)$ [-]", None),
    )
    for r, c, series, color, ylabel, title in panels:
        axes[r, c].plot(t_rel[mask], series[mask], color=color, lw=1.1)
        axes[r, c].set_ylabel(ylabel, fontsize=9, weight="normal")
        if title:
            axes[r, c].set_title(title, fontsize=10, weight="bold")
        if r == 1:
            axes[r, c].set_xlabel("Relative Time [s]", fontsize=9, weight="normal")
        axes[r, c].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_figure(fig, out_dir / f"inputs_{param_str}.pdf", "Input verification plot", cfg.save_plots)
    return fig


def plot_result_spectrum(
    case_meta: dict,
    test_res: RolloutResult,
    out_dir: Path,
    param_str: str,
    cfg: Config,
    f_1p_ref: float | None,
) -> plt.Figure:
    max_f = min(cfg.max_spectrum_freq, 0.5 / test_res.dt)
    f_true, a_true = compute_discrete_fft_amplitude(test_res.true_fx, test_res.dt, max_f)
    f_pred, a_pred = compute_discrete_fft_amplitude(test_res.pred_fx, test_res.dt, max_f)

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.vlines(f_true, 0, a_true, color="black", alpha=0.65, lw=1.1, label="True $\\Delta F_x$")
    ax.vlines(f_pred, 0, a_pred, color="crimson", alpha=0.88, lw=0.95, label="Pred $\\Delta F_x$")

    f_ex = case_meta.get("frequency")
    if f_ex is not None and f_ex <= max_f:
        ax.axvline(f_ex, color="navy", linestyle="--", lw=0.9, alpha=0.75, label=f"$f_e$ ({f_ex:g} Hz)")
    f1p = f_1p_ref if f_1p_ref is not None else (cfg.rotor_rpm / 60.0)
    for k, lbl in ((1, "1P"), (2, "2P"), (3, "3P")):
        f_ref = k * f1p
        if f_ref <= max_f:
            ax.axvline(f_ref, color="gray", linestyle=":", lw=0.9, alpha=0.8, label=f"{lbl} ({f_ref:.2f} Hz)")

    ax.set_xlim(0.0, max_f)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("FFT Amplitude [N]")
    ax.set_title(f"Rollout Spectrum — {case_meta['name']} (NRMSE={test_res.nrmse * 100:.1f}%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    out_path = out_dir / f"spectrum_{case_meta['name'].replace('surge_', '')}_{param_str}.pdf"
    save_figure(fig, out_path, "Result spectrum plot", cfg.save_plots)
    return fig


def plot_before_after_timeseries_and_spectra(
    case_meta: dict,
    raw_full: LoadedRun,
    test_res: RolloutResult,
    out_dir: Path,
    param_str: str,
    cfg: Config,
    f_1p_ref: float | None,
) -> plt.Figure:
    raw_fx_fluct = raw_full.targets[:, 0] * cfg.q_dyn_thrust
    max_f_raw = min(cfg.max_spectrum_freq, 0.5 / raw_full.dt)
    max_f_proc = min(cfg.max_spectrum_freq, 0.5 / test_res.dt)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), sharex="col")

    n_raw = min(len(raw_fx_fluct), max(1, int(round(cfg.before_after_zoom_sec / raw_full.dt))))
    axes[0, 0].plot(raw_full.t_rel[:n_raw], raw_fx_fluct[:n_raw], color="0.35", lw=0.7, label="Raw $\\Delta F_x$")
    axes[0, 0].set_ylabel("$\\Delta F_x$ [N]")
    axes[0, 0].set_title(f"Before Processing — Time Series ({1.0 / raw_full.dt:.0f} Hz)")
    axes[0, 0].grid(True, linestyle=":", alpha=0.5)
    axes[0, 0].legend(loc="upper right", fontsize=8)

    f_raw, a_raw = compute_discrete_fft_amplitude(raw_fx_fluct, raw_full.dt, max_f_raw)
    axes[0, 1].vlines(f_raw, 0, a_raw, color="0.35", lw=0.9, label="Raw FFT")
    axes[0, 1].set_xlim(0.0, max_f_raw)
    axes[0, 1].set_ylabel("FFT Amp [N]")
    axes[0, 1].set_title("Before Processing — Discrete FFT")
    axes[0, 1].grid(True, linestyle=":", alpha=0.5)
    axes[0, 1].legend(loc="upper right", fontsize=8)

    n_proc = min(len(test_res.true_fx), max(1, int(round(cfg.before_after_zoom_sec / test_res.dt))))
    t_proc = np.arange(n_proc) * test_res.dt
    axes[1, 0].plot(t_proc, test_res.true_fx[:n_proc], color="black", alpha=0.65, lw=1.0, label="Filtered/Decimated True")
    axes[1, 0].plot(t_proc, test_res.pred_fx[:n_proc], color="crimson", lw=1.0, label="LSTM Pred")
    axes[1, 0].set_xlabel("Relative Time [s]")
    axes[1, 0].set_ylabel("$\\Delta F_x$ [N]")
    axes[1, 0].set_title(f"After Processing — Time Series ({1.0 / test_res.dt:.0f} Hz)")
    axes[1, 0].grid(True, linestyle=":", alpha=0.5)
    axes[1, 0].legend(loc="upper right", fontsize=8)

    f_true, a_true = compute_discrete_fft_amplitude(test_res.true_fx, test_res.dt, max_f_proc)
    f_pred, a_pred = compute_discrete_fft_amplitude(test_res.pred_fx, test_res.dt, max_f_proc)
    axes[1, 1].vlines(f_true, 0, a_true, color="black", alpha=0.65, lw=1.0, label="True FFT")
    axes[1, 1].vlines(f_pred, 0, a_pred, color="crimson", alpha=0.88, lw=0.85, label="Pred FFT")
    f1p = f_1p_ref if f_1p_ref is not None else (cfg.rotor_rpm / 60.0)
    for k in (1, 2, 3):
        f_ref = k * f1p
        if f_ref <= max_f_proc:
            axes[1, 1].axvline(f_ref, color="gray", linestyle=":", lw=0.8, alpha=0.75)
    axes[1, 1].set_xlim(0.0, max_f_proc)
    axes[1, 1].set_xlabel("Frequency [Hz]")
    axes[1, 1].set_ylabel("FFT Amp [N]")
    axes[1, 1].set_title("After Processing — Discrete FFT")
    axes[1, 1].grid(True, linestyle=":", alpha=0.5)
    axes[1, 1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path = out_dir / f"before_after_{case_meta['name'].replace('surge_', '')}_{param_str}.pdf"
    save_figure(fig, out_path, "Before/after plot", cfg.save_plots)
    return fig


# %% 7. Main Pipeline
# ==============================================================================
def main(cfg: Config = CFG) -> None:
    cfg.validate()
    set_plot_style()
    set_global_seed(cfg.seed)
    device = select_device(cfg.device_override)
    output_dir, model_ckpt, history_ckpt = build_output_paths(__file__, cfg)

    # 1. Discover & split runs
    data_dir = resolve_surge_dir()
    surge_cases = discover_surge_cases(data_dir, cfg)
    train_cases, test_case = select_train_and_test_cases(surge_cases, cfg)
    splits = prepare_splits(train_cases, test_case, cfg)
    norm = compute_norm_stats(splits.train_runs)

    dt_ref = splits.full_train_runs[0].dt
    print("=" * 72)
    print(f"[+] Device: {device} | Mode: {cfg.mode} | Output: {output_dir}")
    print(
        f"[+] fs={1.0 / dt_ref:.1f} Hz | SEQ_LEN={cfg.seq_len} ({cfg.seq_len * dt_ref:.2f} s) | "
        f"{cfg.num_layers}L | INPUT_DIM={cfg.input_dim} (sin={'ON' if cfg.include_excitation_sine else 'OFF'}) | "
        f"RotorClock={'ON' if cfg.include_rotor_clock else 'OFF'} (H={cfg.rotor_harmonics}) | "
        f"ReloadBest={'ON' if cfg.reload_best_checkpoint else 'OFF'}"
    )
    print(f"[+] Train runs ({len(train_cases)}): {[c['name'] for c in train_cases]} | Test run: {test_case['name']}")
    print(f"[+] mean_x={norm.mean_x} | std_x={norm.std_x} | mean_y={norm.mean_y} | std_y={norm.std_y}")
    print("=" * 72)

    # 2. Train or load model
    model, clock, history = train_or_load_model(splits, norm, cfg, device, output_dir, model_ckpt, history_ckpt)
    f1p_learned = float(clock.f_1p.mean().item()) if clock is not None else None
    if clock is not None:
        print(f"[+] Clock @ eval -> {format_clock_state(clock)}")

    # 3. Evaluate train runs (separate Train/Val slices + full rollout)
    train_results: list[RolloutResult] = []
    for full_run, tr_slice, va_slice in zip(splits.full_train_runs, splits.train_runs, splits.val_runs):
        full_res = rollout_run(model, full_run, norm, cfg, device, clock=clock, run_id_val=full_run.run_id)
        if full_res is not None:
            train_results.append(full_res)
        if cfg.mode != "single":
            tr_res = rollout_run(model, tr_slice, norm, cfg, device, clock=clock, run_id_val=tr_slice.run_id)
            va_res = rollout_run(model, va_slice, norm, cfg, device, clock=clock, run_id_val=va_slice.run_id)
            if tr_res is not None and va_res is not None:
                print(
                    f"[Train/Val Split] {full_run.meta['name']:26s} | "
                    f"Train NRMSE: {tr_res.nrmse * 100:.2f}% | Val NRMSE: {va_res.nrmse * 100:.2f}%"
                )

    for res in train_results:
        print(
            f"[Train Rollout]   {res.name:26s} | Fx NRMSE: {res.nrmse * 100:.2f}% "
            f"(early 0-{cfg.early_split_sec:g}s: {res.early_nrmse * 100:.2f}% | late: {res.late_nrmse * 100:.2f}%)"
        )

    # 4. Evaluate test run (Kin-Only + strictly causal phi_0 lock when clock is ON)
    test_run = load_surge_run(test_case, cfg, apply_filter=True, run_id=0)
    if clock is not None and cfg.mode != "single":
        kin_res = rollout_run(model, test_run, norm, cfg, device, clock=clock, use_rotor_branch=False)
        if kin_res is not None:
            print(f"[Test Kin-Only]   {test_run.meta['name']:26s} | Open-Loop Fx NRMSE: {kin_res.nrmse * 100:.2f}%")
        f_lock, phi_lock, used_sec = lock_test_phase_causal(
            model, clock, norm.scale_x(test_run.inputs), norm.scale_y(test_run.targets),
            test_run.t_rel, test_run.dt, cfg.test_phase_lock_sec, device,
        )
        print(
            f"[Causal Lock]     {test_run.meta['name']:26s} | f_1P={f_lock:.5f} Hz | "
            f"phi_0={np.rad2deg(phi_lock):+.1f} deg (first {used_sec:.2f}s of Fx)"
        )
        test_res = rollout_run(
            model, test_run, norm, cfg, device, clock=clock, use_rotor_branch=True,
            fixed_f1p=f_lock, fixed_phi0=phi_lock, fixed_tmid=0.0,
        )
    else:
        test_res = rollout_run(
            model, test_run, norm, cfg, device, clock=clock, run_id_val=0 if clock is not None else None
        )

    if test_res is None:
        raise ValueError(f"Test run '{test_case['name']}' is shorter than seq_len={cfg.seq_len}.")

    print(
        f"[Test Rollout]    {test_res.name:26s} | Fx NRMSE: {test_res.nrmse * 100:.2f}% "
        f"(early 0-{cfg.early_split_sec:g}s: {test_res.early_nrmse * 100:.2f}% | late: {test_res.late_nrmse * 100:.2f}%)"
    )

    # 5. Export plots
    param_str = f"{cfg.num_layers}L_ep{len(history.get('epoch', [])) or cfg.epochs}"
    figs: list[plt.Figure] = []

    if cfg.plot_convergence:
        fig = plot_convergence_profile(history, output_dir, param_str, cfg)
        if fig is not None:
            figs.append(fig)

    if cfg.plot_rollout and train_results:
        figs.append(plot_rollout_with_steady_window(train_results[0], test_res, output_dir, param_str, cfg))

    if cfg.plot_input_check:
        raw_dec_run = load_surge_run(test_case, cfg, apply_filter=False, decimate_to_target=cfg.enable_decimate)
        figs.append(plot_input_channel_check(test_case["name"], raw_dec_run, norm.scale_x(test_run.inputs), output_dir, param_str, cfg))

    if cfg.plot_result_spectrum:
        figs.append(plot_result_spectrum(test_case, test_res, output_dir, param_str, cfg, f1p_learned))

    if cfg.plot_before_after_diag:
        raw_full_run = load_surge_run(test_case, cfg, apply_filter=False, decimate_to_target=False)
        figs.append(plot_before_after_timeseries_and_spectra(test_case, raw_full_run, test_res, output_dir, param_str, cfg, f1p_learned))

    # 6. Display or close
    if cfg.show_plots:
        plt.show()
    else:
        for fig in figs:
            plt.close(fig)


if __name__ == "__main__":
    main()