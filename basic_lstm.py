"""
NETTUNO Experiment 1: Square-One Surge LSTM (Full-Sequence Target, 1 Output: Fx / C_T)
FLOW Research Group - VUB / ULB (BRUFACE)

Baseline pipeline on pure surge runs using full-sequence targets:
- Inputs: [xi(t), epsilon(t)] + optional sin(2*pi*f_e*t) excitation clock
- Optional zero-leakage learnable rotor clock (NO My input!): shared f_1P + per-run phi_0_r
    y_hat(t) = y_kin + sum_{k in H} [(a_k0 + da_k(feat))*sin(k*psi) + (b_k0 + db_k(feat))*cos(k*psi)]
- Target: Full-sequence C_T(t) of shape (N_sub, SEQ_LEN, 1) from zero-mean Fx fluctuations
- Supports 1-run sanity check, 2-run train -> 1-run test mode, or multi-run train/test split
- Exports rollout (full + fixed/adaptive post-warmup 5s window), convergence, input-check,
  rollout spectrum, and before/after diagnostics
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path
import sys
import re
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter, filtfilt, savgol_filter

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
# 1. USER CONTROL DASHBOARD (SQUARE ONE: SURGE, FULL-SEQ TARGET, 1 OUTPUT = Fx)
# ==============================================================================
EXPERIMENT_1_ROOT = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Experiments\Experiment 1"
)

DATA_FLAGS = {
    "surge_data": True,
    "pitch_data": False,
    "surge_bladepitch_data": False,
}


def resolve_surge_dir() -> Path:
    for candidate in (
        EXPERIMENT_1_ROOT / "surge_data",
        EXPERIMENT_1_ROOT / "motion_data" / "surge_data",
        EXPERIMENT_1_ROOT / "surge" / "surge_data",
    ):
        if candidate.is_dir():
            return candidate
    return EXPERIMENT_1_ROOT / "surge_data"


DATA_DIR = resolve_surge_dir()

# Reproducibility & execution flags
SEED = 42
DEVICE_OVERRIDE = None   # None -> auto ("cuda" if available else "cpu"), or "cpu" / "cuda"
FORCE_RETRAIN = True
SAVE_MODELS = True
RELOAD_BEST_CHECKPOINT = False   # True reloads best Val MSE (model+clock); False keeps epoch-1000 weights
SAVE_PLOTS = True
SHOW_PLOTS = True

# Plot selector flags
PLOT_ROLLOUT = True
PLOT_CONVERGENCE = True
PLOT_INPUT_CHECK = True
PLOT_RESULT_SPECTRUM = True
PLOT_BEFORE_AFTER_DIAG = True

# Training/evaluation run mode:
# - SINGLE_RUN_SANITY_CHECK=True: trains & rolls out on ONE run
# - TWO_RUN_TRAIN_ONE_TEST=True (when SINGLE_RUN_SANITY_CHECK=False): trains on 2 runs, tests on 1 run
# - Both False: multi-run train/val/test split
SINGLE_RUN_SANITY_CHECK = False
TWO_RUN_TRAIN_ONE_TEST = True

SINGLE_RUN_NAME = None                                         # Used when SINGLE_RUN_SANITY_CHECK=True
TRAIN_RUN_NAMES = ["surge_F1d0_A0d032", "surge_F1d0_A0d048"]   # Same-frequency 1.0 Hz baseline pair
TEST_RUN_NAME = None                                           # e.g. "surge_F1d0_A0d016", or None to auto-pick
TRAIN_VAL_RUN_SPLIT = 0.85                                     # Fraction of the 2 train runs used for train vs. val

# Optional excitation sine input: sin(2 * pi * f_e * t)
INCLUDE_EXCITATION_SINE = False
EARLY_SPLIT_SEC = 1.5

# Zero-leakage learnable rotor clock (NO My input; initialized strictly on train Fx)
INCLUDE_ROTOR_CLOCK = True
ROTOR_HARMONICS = (1, 2, 3)         # Drives 1P, 2P, 3P from one shared rotor angle
GLOBAL_SHARED_F1P = True            # True: 1 shared f_1P (set False if mixing ~3.904 Hz & ~3.919 Hz sessions)
CLOCK_F1P_SEARCH_BAND = (3.75, 4.10)
CLOCK_LR_PHI = 1e-2                 # Per-run initial phase learning rate
CLOCK_LR_F1P = 5e-5                 # Gentle LR so f_1P doesn't jump cycle aliases
ROT_BASE_LR = 1e-2                  # Static 1P..HP harmonic carrier learning rate
TEST_PHASE_LOCK_SEC = 5.0           # Strictly causal warm-up window for 1-scalar phi_0_test lock

# Post-warmup comparison window (after initial damping settles)
USE_FIXED_WARMUP_WINDOW = True
FIXED_WARMUP_SEC = 5.0           # Start comparison window at 5.0 s when USE_FIXED_WARMUP_WINDOW=True
ENABLE_ADAPTIVE_STEADY_WINDOW = True
STEADY_SMOOTH_SEC = 0.50         # Rolling RMS window used to judge local stabilization
STEADY_HOLD_SEC = 0.50           # Must stay below threshold for this duration to lock t_steady
STEADY_ERR_FRAC_OF_RANGE = 0.12  # Local rolling RMSE <= fraction * (max-min of true_fx)
POST_WARMUP_WINDOW_SEC = 5.0     # Length of the post-warmup comparison window

# Run screening on epsilon = V_hub / U_inf
INCLUDE_ALL_RUNS = False
MIN_EPSILON = None
MAX_EPSILON = 0.35

# Filtering ("butterworth" or "savgol") + post-filter decimation
FILTER_TYPE = "savgol"
FILTER_CUTOFF = 20.0
FILTER_ORDER = 2
SG_POLYORDER = 3

ENABLE_DECIMATE = True
TARGET_FS = 100.0        # Decimate to 100 Hz after zero-phase filtering (Nyquist = 50 Hz)

# Full-sequence windowing & split
# At 100 Hz (dt = 0.01 s), SEQ_LEN = 500 is 5.0 s.
SEQ_LEN = 500
STRIDE = 1
SEQ_TRAN_SKIP = 10        # Initial steps inside each window skipped in loss (0 = all steps)
ROLLOUT_WARMUP_SKIP = 10  # Initial steps inside each window skipped during rollout averaging
SPLIT_RATIO = 0.80
TEST_SELECTION = "middle"  # "middle" or "last" (used in multi-run split mode)

# Plot windows & spectrum settings
PLOT_DURATION_SEC = 5.0
DIAG_ZOOM_WINDOW = (0.0, 5.0)       # None for full duration
BEFORE_AFTER_ZOOM_SEC = 5.0
MAX_SPECTRUM_FREQ = 25.0
ROTOR_RPM = 240.0                   # Fallback reference if INCLUDE_ROTOR_CLOCK=False

# Full-sequence 1-output LSTM architecture: (B, SEQ_LEN, INPUT_DIM) -> (B, SEQ_LEN, 1)
INPUT_DIM = 3 if INCLUDE_EXCITATION_SINE else 2
OUTPUT_DIM = 1
NUM_LAYERS = 2          # Set to 1 in a separate run to compare against this 2L baseline
HIDDEN_DIM = 64
DENSE1_DIM = 32
DROPOUT = 0.05

# Training & VRAM-safe evaluation hyperparameters
EPOCHS = 1000
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
LR_FACTOR = 0.8
LR_PATIENCE = 8
MIN_LR = 1e-6
GRAD_CLIP = 1.0
EVAL_CHUNK_SIZE = 128

# 1:75 scale DTU 10MW wind tunnel & dynamic pressure constants
D_ROTOR = 2.381
R_ROTOR = D_ROTOR / 2.0
U_INF = 3.90
RHO_AIR = 1.225
A_ROTOR = np.pi * (R_ROTOR ** 2)
Q_DYN_THRUST = 0.5 * RHO_AIR * A_ROTOR * (U_INF ** 2)

# Output directory under ...\Plots\<script_name> (kept compact for Windows MAX_PATH)
if SINGLE_RUN_SANITY_CHECK:
    _mode_tag = "1r"
elif TWO_RUN_TRAIN_ONE_TEST:
    _mode_tag = "2t1"
else:
    _mode_tag = TEST_SELECTION[:3]
_eps_tag = "all" if INCLUDE_ALL_RUNS else f"e{MIN_EPSILON or 0:g}-{MAX_EPSILON or 'inf'}"
_fs_tag = f"f{int(round(TARGET_FS))}" if ENABLE_DECIMATE else "fr"
_filt_tag = "sg" if FILTER_TYPE.lower() == "savgol" else "bw"
_sin_tag = "sin" if INCLUDE_EXCITATION_SINE else "ns"
_clk_tag = "ck" if INCLUDE_ROTOR_CLOCK else "nc"
_win_tag = f"w{FIXED_WARMUP_SEC:g}" if USE_FIXED_WARMUP_WINDOW else "wa"
_test_tag = (TEST_RUN_NAME or "auto").replace("surge_", "")
_run_tag = (
    f"{_fs_tag}_q{SEQ_LEN}_s{STRIDE}_{_filt_tag}_"
    f"{NUM_LAYERS}L_{_sin_tag}_{_clk_tag}_{_win_tag}_{_mode_tag}_{_eps_tag}_{_test_tag}"
)
OUTPUT_DIR = get_script_plot_dir(__file__) / _run_tag
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CHECKPOINT = OUTPUT_DIR / "best_surge_fx_fullseq_lstm.pt"
HISTORY_CHECKPOINT = OUTPUT_DIR / "training_history_fullseq.pt"


# ==============================================================================
# 2. SEED, DEVICE & PREPROCESSING HELPERS
# ==============================================================================
def set_global_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_global_seed(SEED)
DEVICE = (
    torch.device(DEVICE_OVERRIDE)
    if DEVICE_OVERRIDE is not None
    else torch.device("cuda" if torch.cuda.is_available() else "cpu")
)
print(f"[+] Device: {DEVICE} | Output Dir: {OUTPUT_DIR}")


def filter_signal_zero_phase(
    sig: np.ndarray, fs: float, cutoff: float = FILTER_CUTOFF, order: int = FILTER_ORDER
) -> np.ndarray:
    nyq = 0.5 * fs
    normal_cutoff = min(cutoff / nyq, 0.99)
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    dc = np.mean(sig)
    return filtfilt(b, a, sig - dc) + dc


def compute_discrete_fft_amplitude(sig: np.ndarray, dt: float, max_freq: float = MAX_SPECTRUM_FREQ):
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)
    if n < 2:
        return np.array([]), np.array([])
    detrended = sig - np.mean(sig)
    freqs = np.fft.rfftfreq(n, d=dt)
    amps = (2.0 / n) * np.abs(np.fft.rfft(detrended))
    mask = (freqs >= 0.05) & (freqs <= min(max_freq, 0.5 / dt))
    return freqs[mask], amps[mask]


def parse_case(file_path: Path) -> dict:
    stem = file_path.stem
    freq_match = re.search(r"F(\d+d\d+)", stem)
    amp_match = re.search(r"A(\d+d\d+)", stem)
    php_match = re.search(r"php([+-]?\d+)", stem)
    motion = stem.split("_")[0].lower()
    freq = float(freq_match.group(1).replace("d", ".")) if freq_match else None
    amp = float(amp_match.group(1).replace("d", ".")) if amp_match else None

    if freq is not None and amp is not None and motion == "surge":
        v_hub = 2.0 * np.pi * freq * amp
        epsilon = float(v_hub / U_INF)
    else:
        epsilon = None

    return {
        "path": file_path,
        "name": stem,
        "motion": motion,
        "frequency": freq,
        "amplitude": amp,
        "php": int(php_match.group(1)) if php_match else None,
        "epsilon": epsilon,
    }


def load_and_preprocess_surge_fx(
    file_path: Path,
    apply_filter: bool = True,
    decimate_to_target: bool = ENABLE_DECIMATE,
    excitation_freq: float | None = None,
):
    col_names = ["time", "displacement", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    df = pd.read_csv(file_path, names=col_names, header=None)

    time_arr = df["time"].to_numpy(dtype=np.float32)
    dt = float(np.median(np.diff(time_arr)))
    fs = 1.0 / dt
    raw_disp = df["displacement"].to_numpy(dtype=np.float32)

    if apply_filter:
        if FILTER_TYPE.lower() == "butterworth":
            disp_filt = filter_signal_zero_phase(raw_disp, fs, cutoff=FILTER_CUTOFF, order=FILTER_ORDER)
            disp_vel = np.gradient(disp_filt, dt)
        elif FILTER_TYPE.lower() == "savgol":
            calc_win = int(np.round(((SG_POLYORDER + 1) * fs) / (2.0 * np.pi * FILTER_CUTOFF)))
            win_len = calc_win if calc_win % 2 != 0 else calc_win + 1
            win_len = max(win_len, SG_POLYORDER + 2 if (SG_POLYORDER + 2) % 2 == 1 else SG_POLYORDER + 3)
            disp_filt = savgol_filter(raw_disp, window_length=win_len, polyorder=SG_POLYORDER, deriv=0)
            disp_vel = savgol_filter(raw_disp, window_length=win_len, polyorder=SG_POLYORDER, deriv=1, delta=dt)
        else:
            raise ValueError(f"Unknown FILTER_TYPE: '{FILTER_TYPE}'.")
    else:
        disp_filt = raw_disp
        disp_vel = np.gradient(raw_disp, dt)

    fx = df["Fx"].to_numpy(dtype=np.float32)
    if apply_filter:
        if FILTER_TYPE.lower() == "butterworth":
            fx = filter_signal_zero_phase(fx, fs, cutoff=FILTER_CUTOFF, order=FILTER_ORDER)
        elif FILTER_TYPE.lower() == "savgol":
            fx = savgol_filter(fx, window_length=win_len, polyorder=SG_POLYORDER, deriv=0)

    # Anti-aliasing guard before integer decimation (essential for savgol, harmless for butterworth)
    if decimate_to_target and TARGET_FS is not None and fs > TARGET_FS * 1.05:
        q = max(1, int(round(fs / TARGET_FS)))
        if q > 1:
            aa_cutoff = min(FILTER_CUTOFF if apply_filter else 0.4 * (fs / q), 0.45 * (fs / q))
            disp_filt = filter_signal_zero_phase(disp_filt, fs, cutoff=aa_cutoff, order=4)
            disp_vel = filter_signal_zero_phase(disp_vel, fs, cutoff=aa_cutoff, order=4)
            fx = filter_signal_zero_phase(fx, fs, cutoff=aa_cutoff, order=4)

            time_arr = time_arr[::q]
            disp_filt = disp_filt[::q]
            disp_vel = disp_vel[::q]
            fx = fx[::q]
            dt = float(np.median(np.diff(time_arr)))

    xi = disp_filt / D_ROTOR
    epsilon = disp_vel / U_INF

    if INCLUDE_EXCITATION_SINE:
        t_rel = (time_arr - time_arr[0]).astype(np.float64)
        f_e = float(excitation_freq) if excitation_freq is not None else 0.0
        sin_fe = np.sin(2.0 * np.pi * f_e * t_rel).astype(np.float32)
        inputs = np.column_stack([xi, epsilon, sin_fe]).astype(np.float32)
    else:
        inputs = np.column_stack([xi, epsilon]).astype(np.float32)

    # Zero-mean fluctuations to avoid session-to-session load-cell tare bias
    fx_fluct = fx - np.mean(fx)
    c_t_fluct = (fx_fluct / Q_DYN_THRUST).astype(np.float32)[:, None]
    return time_arr, dt, inputs, c_t_fluct


def estimate_clock_init_from_fx(
    t_list: list[np.ndarray],
    targ_list: list[np.ndarray],
    search_band: tuple[float, float] = CLOCK_F1P_SEARCH_BAND,
    harmonics: tuple[int, ...] = ROTOR_HARMONICS,
):
    """Leak-free multi-harmonic GLRT 1P frequency & phase initializer on train Fx ONLY."""
    prep, t_mids = [], []
    for t_arr, targ in zip(t_list, targ_list):
        t = t_arr.astype(np.float64)
        tm = 0.5 * (t[0] + t[-1])
        y = targ[:, 0].astype(np.float64) - np.mean(targ[:, 0])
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


def compute_early_late_nrmse(true_fx: np.ndarray, pred_fx: np.ndarray, dt: float, split_sec: float = EARLY_SPLIT_SEC):
    n_early = min(len(true_fx), max(1, int(round(split_sec / max(dt, 1e-8)))))
    denom = max(float(np.max(true_fx) - np.min(true_fx)), 1e-8)
    early_rmse = float(np.sqrt(np.mean((true_fx[:n_early] - pred_fx[:n_early]) ** 2)))
    if n_early < len(true_fx):
        late_rmse = float(np.sqrt(np.mean((true_fx[n_early:] - pred_fx[n_early:]) ** 2)))
        late_nrmse = late_rmse / denom
    else:
        late_nrmse = float("nan")
    return early_rmse / denom, late_nrmse


def find_steady_window_start(
    true_fx: np.ndarray,
    pred_fx: np.ndarray,
    dt: float,
    smooth_sec: float = STEADY_SMOOTH_SEC,
    hold_sec: float = STEADY_HOLD_SEC,
    err_frac: float = STEADY_ERR_FRAC_OF_RANGE,
    window_sec: float = POST_WARMUP_WINDOW_SEC,
):
    """Finds the first index where rolling RMSE stays below threshold for hold_sec,
    then returns (start_idx, end_idx, locked_flag, rolling_rmse_n).
    """
    n = len(true_fx)
    win_n = min(n, max(1, int(round(window_sec / max(dt, 1e-8)))))
    smooth_n = min(n, max(1, int(round(smooth_sec / max(dt, 1e-8)))))
    hold_n = min(n, max(1, int(round(hold_sec / max(dt, 1e-8)))))

    sq_err = (true_fx.astype(np.float64) - pred_fx.astype(np.float64)) ** 2
    kernel = np.ones(smooth_n, dtype=np.float64) / smooth_n
    rolling_rmse = np.sqrt(np.convolve(sq_err, kernel, mode="same"))

    denom = max(float(np.max(true_fx) - np.min(true_fx)), 1e-8)
    rolling_nrmse = rolling_rmse / denom

    below = rolling_nrmse <= err_frac
    locked_idx = None
    run_len = 0
    max_start = max(0, n - win_n)

    for i in range(n):
        run_len = (run_len + 1) if below[i] else 0
        if run_len >= hold_n:
            cand = i - hold_n + 1
            if cand <= max_start:
                locked_idx = cand
                break

    if locked_idx is not None:
        return locked_idx, locked_idx + win_n, True, rolling_nrmse

    fallback_start = max(0, n - win_n)
    return fallback_start, fallback_start + win_n, False, rolling_nrmse


def slice_fixed_warmup_window(
    true_fx: np.ndarray,
    pred_fx: np.ndarray,
    dt: float,
    warmup_sec: float = FIXED_WARMUP_SEC,
    window_sec: float = POST_WARMUP_WINDOW_SEC,
):
    n = len(true_fx)
    win_n = min(n, max(1, int(round(window_sec / max(dt, 1e-8)))))
    start_idx = min(max(0, int(round(warmup_sec / max(dt, 1e-8)))), max(0, n - win_n))
    end_idx = min(n, start_idx + win_n)
    t_win = np.arange(end_idx - start_idx) * dt + (start_idx * dt)
    win_nrmse = compute_window_nrmse(true_fx[start_idx:end_idx], pred_fx[start_idx:end_idx])
    return start_idx, end_idx, t_win, win_nrmse


def compute_window_nrmse(true_sub: np.ndarray, pred_sub: np.ndarray) -> float:
    denom = max(float(np.max(true_sub) - np.min(true_sub)), 1e-8)
    return float(np.sqrt(np.mean((true_sub - pred_sub) ** 2)) / denom)


class SubsequenceDataset(Dataset):
    def __init__(self, X: torch.Tensor, Y: torch.Tensor, T: torch.Tensor, R: torch.Tensor):
        self.X = X
        self.Y = Y
        self.T = T
        self.R = R

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.T[idx], self.R[idx]


class LearnableRotorClock(nn.Module):
    """Constant-frequency trainable rotor clock: psi_r(t) = 2*pi*f_1P*(t - t_mid_r) + phi_0_r."""

    def __init__(
        self,
        num_runs: int,
        t_mids: list[float],
        f_init: float = 3.919,
        phi_inits: list[float] | None = None,
        harmonics: tuple[int, ...] = ROTOR_HARMONICS,
        shared_f1p: bool = GLOBAL_SHARED_F1P,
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
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        dense1_dim: int = DENSE1_DIM,
        output_dim: int = OUTPUT_DIM,
        dropout: float = DROPOUT,
        use_rotor_clock: bool = INCLUDE_ROTOR_CLOCK,
        harmonics: tuple[int, ...] = ROTOR_HARMONICS,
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

    def predict_components(self, x, states=None):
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
        x,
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
            basis = clock(
                t_rel,
                run_id=run_id,
                fixed_f1p=fixed_f1p,
                fixed_phi0=fixed_phi0,
                fixed_tmid=fixed_tmid,
            )
            y_rot = (ab_total * basis.unsqueeze(2)).sum(dim=-1)
            return y_kin + y_rot, states
        return y_kin, states


def compute_seq_loss(criterion: nn.Module, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    skip = min(max(SEQ_TRAN_SKIP, 0), preds.size(1) - 1)
    return criterion(preds[:, skip:, :], targets[:, skip:, :])


def predict_chunked(
    model: nn.Module,
    X_cpu: torch.Tensor,
    clock: LearnableRotorClock | None = None,
    T_cpu: torch.Tensor | None = None,
    R_cpu: torch.Tensor | None = None,
    use_rotor_branch: bool = True,
    fixed_f1p: float | None = None,
    fixed_phi0: float | None = None,
    fixed_tmid: float | None = None,
    chunk_size: int = EVAL_CHUNK_SIZE,
) -> torch.Tensor:
    model.eval()
    if clock is not None:
        clock.eval()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    preds = []
    with torch.no_grad():
        for i in range(0, X_cpu.size(0), chunk_size):
            bx = X_cpu[i : i + chunk_size].to(DEVICE, non_blocking=True)
            bt = T_cpu[i : i + chunk_size].to(DEVICE, non_blocking=True) if T_cpu is not None else None
            br = R_cpu[i : i + chunk_size].to(DEVICE, non_blocking=True) if R_cpu is not None else None
            out, _ = model(
                bx,
                clock=clock,
                t_rel=bt,
                run_id=br,
                use_rotor_branch=use_rotor_branch,
                fixed_f1p=fixed_f1p,
                fixed_phi0=fixed_phi0,
                fixed_tmid=fixed_tmid,
            )
            preds.append(out.cpu())
            del bx, bt, br, out
    return torch.cat(preds, dim=0)


def lock_test_phase_causal(
    model: SurgeThrustFullSeqLSTM,
    clock: LearnableRotorClock,
    inp_scaled: np.ndarray,
    targ_scaled: np.ndarray,
    t_rel: np.ndarray,
    dt: float,
    lock_sec: float = TEST_PHASE_LOCK_SEC,
):
    """Strictly causal 1-scalar phi_0_test lock on first lock_sec seconds (f_1P & weights frozen)."""
    model.eval()
    clock.eval()
    lock_n = min(len(inp_scaled), max(20, int(round(lock_sec / max(dt, 1e-8)))))
    bx = torch.from_numpy(inp_scaled[:lock_n]).unsqueeze(0).to(DEVICE)
    y_true = torch.from_numpy(targ_scaled[:lock_n]).unsqueeze(0).to(DEVICE)
    t_lock = torch.from_numpy((t_rel[:lock_n] - t_rel[0]).astype(np.float32)).unsqueeze(0).to(DEVICE)
    f_fixed = float(clock.f_1p.mean().item())

    with torch.no_grad():
        y_kin, ab_total, _ = model.predict_components(bx)
        phis = torch.linspace(-np.pi, np.pi, 361, device=DEVICE)[:-1]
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


def rollout_full_sequence_run(
    model: nn.Module,
    inp_scaled: np.ndarray,
    targ_scaled: np.ndarray,
    mean_y: np.ndarray,
    std_y: np.ndarray,
    t_rel: np.ndarray | None = None,
    clock: LearnableRotorClock | None = None,
    run_id_val: int | None = None,
    use_rotor_branch: bool = True,
    fixed_f1p: float | None = None,
    fixed_phi0: float | None = None,
    fixed_tmid: float | None = None,
    rollout_stride: int = 1,
    warmup_skip: int = ROLLOUT_WARMUP_SKIP,
):
    T = len(inp_scaled)
    if T < SEQ_LEN:
        return None

    skip = min(max(warmup_skip, 0), SEQ_LEN - 1)
    starts = np.arange(0, T - SEQ_LEN + 1, max(1, rollout_stride))
    idx_mat = starts[:, None] + np.arange(SEQ_LEN)
    X_seq = torch.from_numpy(inp_scaled[idx_mat])
    T_seq = torch.from_numpy(t_rel[idx_mat].astype(np.float32)) if t_rel is not None else None
    R_seq = torch.full((len(starts),), int(run_id_val), dtype=torch.long) if run_id_val is not None else None

    pred_wins = predict_chunked(
        model,
        X_seq,
        clock=clock,
        T_cpu=T_seq,
        R_cpu=R_seq,
        use_rotor_branch=use_rotor_branch,
        fixed_f1p=fixed_f1p,
        fixed_phi0=fixed_phi0,
        fixed_tmid=fixed_tmid,
        chunk_size=EVAL_CHUNK_SIZE,
    ).numpy()[:, :, 0]

    sum_preds = np.zeros(T, dtype=np.float64)
    counts = np.zeros(T, dtype=np.float64)

    for w_idx, s in enumerate(starts):
        sum_preds[s + skip : s + SEQ_LEN] += pred_wins[w_idx, skip:]
        counts[s + skip : s + SEQ_LEN] += 1.0

    valid = counts > 0
    pred_norm = np.zeros(T, dtype=np.float32)
    pred_norm[valid] = (sum_preds[valid] / counts[valid]).astype(np.float32)

    pred_fx = (pred_norm[valid] * std_y[0] + mean_y[0]) * Q_DYN_THRUST
    true_fx = (targ_scaled[valid, 0] * std_y[0] + mean_y[0]) * Q_DYN_THRUST
    denom = max(float(np.max(true_fx) - np.min(true_fx)), 1e-8)
    nrmse = float(np.sqrt(np.mean((true_fx - pred_fx) ** 2)) / denom)
    return true_fx, pred_fx, nrmse


# ==============================================================================
# 3. PLOTTING HELPERS
# ==============================================================================
def plot_convergence_profile(history: dict, out_dir: Path, param_str: str, save_plots: bool = True):
    if not history or len(history.get("epoch", [])) == 0:
        return None
    epochs_arr = history["epoch"]
    fig_conv, ax_conv = plt.subplots(figsize=(7.5, 4.0))
    ax_conv.plot(epochs_arr, history["train_loss"], color="#0055d4", lw=1.6, label="Train MSE (Full-Seq)")
    if "val_loss" in history and len(history["val_loss"]) == len(epochs_arr):
        ax_conv.plot(epochs_arr, history["val_loss"], color="#d95f02", lw=1.4, linestyle="--", label="Val MSE (Full-Seq)")
    if (best_ep := history.get("best_epoch", 0)) > 0:
        ax_conv.axvline(best_ep, color="0.35", linestyle=":", lw=1.2, label=f"Best ep {best_ep}")
    ax_conv.set_xlabel("Epoch", fontsize=10, weight="normal")
    ax_conv.set_ylabel("Loss (MSE, Normalized $\\Delta C_T$)", fontsize=10, weight="normal")
    ax_conv.set_title(
        f"LSTM Error Convergence Profile ({len(epochs_arr)} Epochs, Stride {STRIDE}, Seq {SEQ_LEN})",
        fontsize=11,
        weight="bold",
    )
    ax_conv.grid(True, linestyle=":", alpha=0.5)
    ax_conv.legend(loc="upper right", fontsize=9)
    fig_conv.tight_layout()
    if save_plots:
        out_path = out_dir / f"convergence_{param_str}.pdf"
        fig_conv.savefig(out_path, format="pdf", bbox_inches="tight")
        print(f"[+] Convergence plot saved to: {out_path.resolve()}")
    return fig_conv


def plot_input_channel_check(
    case_name: str,
    t_diag: np.ndarray,
    raw_inp: np.ndarray,
    scaled_inp: np.ndarray,
    out_dir: Path,
    param_str: str,
    save_plots: bool = True,
):
    t_rel = t_diag - t_diag[0]
    if DIAG_ZOOM_WINDOW is not None:
        mask = (t_rel >= DIAG_ZOOM_WINDOW[0]) & (t_rel <= DIAG_ZOOM_WINDOW[1])
        if not np.any(mask):
            mask = slice(0, len(t_rel))
    else:
        mask = slice(0, len(t_rel))

    fig_diag, axes_diag = plt.subplots(2, 2, figsize=(10.5, 5.2), sharex=True)
    fig_diag.suptitle(
        f"Input Channel Preprocessing & Scaling Verification ({param_str})",
        fontsize=11,
        weight="bold",
        y=0.98,
    )

    axes_diag[0, 0].plot(t_rel[mask], raw_inp[mask, 0], color="navy", lw=1.1)
    axes_diag[0, 0].set_ylabel(r"Raw $\xi(t)$ [-]", fontsize=9, weight="normal")
    axes_diag[0, 0].set_title(f"Raw Input: {case_name}", fontsize=10, weight="bold")
    axes_diag[0, 0].grid(True, linestyle=":", alpha=0.5)

    axes_diag[0, 1].plot(t_rel[mask], scaled_inp[mask, 0], color="royalblue", lw=1.1)
    axes_diag[0, 1].set_ylabel(r"Standardized $\tilde{\xi}(t)$ [-]", fontsize=9, weight="normal")
    axes_diag[0, 1].set_title(r"Filtered & Standardized $\xi(t)$ ($\mu=0, \sigma=1$)", fontsize=10, weight="bold")
    axes_diag[0, 1].grid(True, linestyle=":", alpha=0.5)

    axes_diag[1, 0].plot(t_rel[mask], raw_inp[mask, 1], color="darkred", lw=1.1)
    axes_diag[1, 0].set_ylabel(r"Raw $\epsilon(t)$ [-]", fontsize=9, weight="normal")
    axes_diag[1, 0].set_xlabel("Relative Time [s]", fontsize=9, weight="normal")
    axes_diag[1, 0].grid(True, linestyle=":", alpha=0.5)

    axes_diag[1, 1].plot(t_rel[mask], scaled_inp[mask, 1], color="crimson", lw=1.1)
    axes_diag[1, 1].set_ylabel(r"Standardized $\tilde{\epsilon}(t)$ [-]", fontsize=9, weight="normal")
    axes_diag[1, 1].set_xlabel("Relative Time [s]", fontsize=9, weight="normal")
    axes_diag[1, 1].grid(True, linestyle=":", alpha=0.5)

    fig_diag.tight_layout()
    if save_plots:
        out_path = out_dir / f"inputs_{param_str}.pdf"
        fig_diag.savefig(out_path, format="pdf", bbox_inches="tight")
        print(f"[+] Input verification plot saved to: {out_path.resolve()}")
    return fig_diag


def plot_result_spectrum(
    case_meta: dict,
    dt: float,
    true_fx: np.ndarray,
    pred_fx: np.ndarray,
    nrmse: float,
    out_dir: Path,
    param_str: str,
    f_1p_ref: float | None = None,
    save_plots: bool = True,
):
    max_f = min(MAX_SPECTRUM_FREQ, 0.5 / dt)
    f_true, a_true = compute_discrete_fft_amplitude(true_fx, dt, max_freq=max_f)
    f_pred, a_pred = compute_discrete_fft_amplitude(pred_fx, dt, max_freq=max_f)

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.vlines(f_true, 0, a_true, color="black", alpha=0.65, linewidth=1.1, label="True $\\Delta F_x$")
    ax.vlines(f_pred, 0, a_pred, color="crimson", alpha=0.88, linewidth=0.95, label="Pred $\\Delta F_x$")

    f_ex = case_meta.get("frequency")
    if f_ex is not None and f_ex <= max_f:
        ax.axvline(f_ex, color="navy", linestyle="--", linewidth=0.9, alpha=0.75, label=f"$f_e$ ({f_ex:g} Hz)")
    f1p = f_1p_ref if f_1p_ref is not None else (ROTOR_RPM / 60.0)
    for k, lbl in ((1, "1P"), (2, "2P"), (3, "3P")):
        f_ref = k * f1p
        if f_ref <= max_f:
            ax.axvline(f_ref, color="gray", linestyle=":", linewidth=0.9, alpha=0.8, label=f"{lbl} ({f_ref:.2f} Hz)")

    ax.set_xlim(0.0, max_f)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("FFT Amplitude [N]")
    ax.set_title(f"Rollout Spectrum — {case_meta['name']} (NRMSE={nrmse*100:.1f}%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    fig.tight_layout()
    if save_plots:
        out_path = out_dir / f"spectrum_{case_meta['name'].replace('surge_', '')}_{param_str}.pdf"
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
        print(f"[+] Result spectrum plot saved to: {out_path.resolve()}")
    return fig


def plot_before_after_timeseries_and_spectra(
    case_meta: dict,
    raw_time: np.ndarray,
    raw_dt: float,
    raw_targ_fx: np.ndarray,
    proc_dt: float,
    proc_true_fx: np.ndarray,
    proc_pred_fx: np.ndarray,
    out_dir: Path,
    param_str: str,
    f_1p_ref: float | None = None,
    save_plots: bool = True,
):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), sharex="col")
    max_f_raw = min(MAX_SPECTRUM_FREQ, 0.5 / raw_dt)
    max_f_proc = min(MAX_SPECTRUM_FREQ, 0.5 / proc_dt)

    n_raw = min(len(raw_targ_fx), max(1, int(round(BEFORE_AFTER_ZOOM_SEC / raw_dt))))
    t_raw = (raw_time[:n_raw] - raw_time[0]) if len(raw_time) >= n_raw else np.arange(n_raw) * raw_dt
    axes[0, 0].plot(t_raw, raw_targ_fx[:n_raw], color="0.35", lw=0.7, label="Raw $\\Delta F_x$")
    axes[0, 0].set_ylabel("$\\Delta F_x$ [N]")
    axes[0, 0].set_title(f"Before Processing — Time Series ({1.0 / raw_dt:.0f} Hz)")
    axes[0, 0].grid(True, linestyle=":", alpha=0.5)
    axes[0, 0].legend(loc="upper right", fontsize=8)

    f_raw, a_raw = compute_discrete_fft_amplitude(raw_targ_fx, raw_dt, max_freq=max_f_raw)
    axes[0, 1].vlines(f_raw, 0, a_raw, color="0.35", lw=0.9, label="Raw FFT")
    axes[0, 1].set_xlim(0.0, max_f_raw)
    axes[0, 1].set_ylabel("FFT Amp [N]")
    axes[0, 1].set_title("Before Processing — Discrete FFT")
    axes[0, 1].grid(True, linestyle=":", alpha=0.5)
    axes[0, 1].legend(loc="upper right", fontsize=8)

    n_proc = min(len(proc_true_fx), max(1, int(round(BEFORE_AFTER_ZOOM_SEC / proc_dt))))
    t_proc = np.arange(n_proc) * proc_dt
    axes[1, 0].plot(t_proc, proc_true_fx[:n_proc], color="black", alpha=0.65, lw=1.0, label="Filtered/Decimated True")
    axes[1, 0].plot(t_proc, proc_pred_fx[:n_proc], color="crimson", lw=1.0, label="LSTM Pred")
    axes[1, 0].set_xlabel("Relative Time [s]")
    axes[1, 0].set_ylabel("$\\Delta F_x$ [N]")
    axes[1, 0].set_title(f"After Processing — Time Series ({1.0 / proc_dt:.0f} Hz)")
    axes[1, 0].grid(True, linestyle=":", alpha=0.5)
    axes[1, 0].legend(loc="upper right", fontsize=8)

    f_true, a_true = compute_discrete_fft_amplitude(proc_true_fx, proc_dt, max_freq=max_f_proc)
    f_pred, a_pred = compute_discrete_fft_amplitude(proc_pred_fx, proc_dt, max_freq=max_f_proc)
    axes[1, 1].vlines(f_true, 0, a_true, color="black", alpha=0.65, lw=1.0, label="True FFT")
    axes[1, 1].vlines(f_pred, 0, a_pred, color="crimson", alpha=0.88, lw=0.85, label="Pred FFT")
    f1p = f_1p_ref if f_1p_ref is not None else (ROTOR_RPM / 60.0)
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
    if save_plots:
        out_path = out_dir / f"before_after_{case_meta['name'].replace('surge_', '')}_{param_str}.pdf"
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
        print(f"[+] Before/after plot saved to: {out_path.resolve()}")
    return fig


def plot_rollout_with_steady_window(
    train_name: str,
    tr_true: np.ndarray,
    tr_pred: np.ndarray,
    tr_nrmse: float,
    dt_tr: float,
    test_name: str,
    te_true: np.ndarray,
    te_pred: np.ndarray,
    te_nrmse: float,
    dt_te: float,
    out_dir: Path,
    param_str: str,
    save_plots: bool = True,
):
    """Left: full start (0..PLOT_DURATION_SEC) to inspect damping.
    Right: fixed post-warmup window (default 5.0-10.0s) or adaptive steady window.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), sharex=False)

    # --- Train full start ---
    n_tr_full = min(len(tr_true), max(1, int(round(PLOT_DURATION_SEC / dt_tr))))
    t_tr_full = np.arange(n_tr_full) * dt_tr
    axes[0, 0].plot(t_tr_full, tr_true[:n_tr_full], color="black", alpha=0.65, lw=1.0, label="True")
    axes[0, 0].plot(t_tr_full, tr_pred[:n_tr_full], color="blue", lw=1.0, label=f"Pred (full {tr_nrmse*100:.1f}%)")
    axes[0, 0].set_ylabel("$\\Delta F_x$ [N]")
    axes[0, 0].set_title(f"Train Start (0–{PLOT_DURATION_SEC:g}s): {train_name}")
    axes[0, 0].grid(True, linestyle=":", alpha=0.5)
    axes[0, 0].legend(loc="upper right", fontsize=8)

    # --- Train post-warmup window ---
    if USE_FIXED_WARMUP_WINDOW:
        s_tr, e_tr, t_tr_win, tr_win_nrmse = slice_fixed_warmup_window(tr_true, tr_pred, dt_tr)
        locked_tr, roll_tr_peak = True, float("nan")
    elif ENABLE_ADAPTIVE_STEADY_WINDOW:
        s_tr, e_tr, locked_tr, roll_tr = find_steady_window_start(tr_true, tr_pred, dt_tr)
        t_tr_win = np.arange(e_tr - s_tr) * dt_tr + (s_tr * dt_tr)
        tr_win_nrmse = compute_window_nrmse(tr_true[s_tr:e_tr], tr_pred[s_tr:e_tr])
        roll_tr_peak = float(np.max(roll_tr) * 100.0)
    else:
        s_tr, e_tr, t_tr_win, tr_win_nrmse = slice_fixed_warmup_window(tr_true, tr_pred, dt_tr, warmup_sec=0.0)
        locked_tr, roll_tr_peak = False, float("nan")

    axes[0, 1].plot(t_tr_win, tr_true[s_tr:e_tr], color="black", alpha=0.65, lw=1.0, label="True")
    axes[0, 1].plot(t_tr_win, tr_pred[s_tr:e_tr], color="blue", lw=1.0, label=f"Pred ({tr_win_nrmse*100:.1f}%)")
    axes[0, 1].set_title(f"Train Post-Warmup Window ({s_tr*dt_tr:.1f}–{e_tr*dt_tr:.1f}s)")
    axes[0, 1].grid(True, linestyle=":", alpha=0.5)
    axes[0, 1].legend(loc="upper right", fontsize=8)

    # --- Test full start ---
    n_te_full = min(len(te_true), max(1, int(round(PLOT_DURATION_SEC / dt_te))))
    t_te_full = np.arange(n_te_full) * dt_te
    if USE_FIXED_WARMUP_WINDOW:
        s_te, e_te, t_te_win, te_win_nrmse = slice_fixed_warmup_window(te_true, te_pred, dt_te)
        locked_te, roll_te_peak = True, float("nan")
    elif ENABLE_ADAPTIVE_STEADY_WINDOW:
        s_te, e_te, locked_te, roll_te = find_steady_window_start(te_true, te_pred, dt_te)
        t_te_win = np.arange(e_te - s_te) * dt_te + (s_te * dt_te)
        te_win_nrmse = compute_window_nrmse(te_true[s_te:e_te], te_pred[s_te:e_te])
        roll_te_peak = float(np.max(roll_te) * 100.0)
    else:
        s_te, e_te, t_te_win, te_win_nrmse = slice_fixed_warmup_window(te_true, te_pred, dt_te, warmup_sec=0.0)
        locked_te, roll_te_peak = False, float("nan")

    axes[1, 0].plot(t_te_full, te_true[:n_te_full], color="black", alpha=0.65, lw=1.0, label="True")
    axes[1, 0].plot(t_te_full, te_pred[:n_te_full], color="red", lw=1.0, label=f"Pred (full {te_nrmse*100:.1f}%)")
    if not USE_FIXED_WARMUP_WINDOW and s_te < n_te_full:
        axes[1, 0].axvline(s_te * dt_te, color="darkgreen", linestyle="--", lw=1.2, label="Steady lock")
    axes[1, 0].set_xlabel("Relative Time [s]")
    axes[1, 0].set_ylabel("$\\Delta F_x$ [N]")
    axes[1, 0].set_title(f"Test Start (0–{PLOT_DURATION_SEC:g}s): {test_name}")
    axes[1, 0].grid(True, linestyle=":", alpha=0.5)
    axes[1, 0].legend(loc="upper right", fontsize=8)

    # --- Test post-warmup window ---
    axes[1, 1].plot(t_te_win, te_true[s_te:e_te], color="black", alpha=0.65, lw=1.0, label="True")
    axes[1, 1].plot(t_te_win, te_pred[s_te:e_te], color="red", lw=1.0, label=f"Pred ({te_win_nrmse*100:.1f}%)")
    axes[1, 1].set_xlabel("Relative Time [s]")
    axes[1, 1].set_title(f"Test Post-Warmup Window ({s_te*dt_te:.1f}–{e_te*dt_te:.1f}s)")
    axes[1, 1].grid(True, linestyle=":", alpha=0.5)
    axes[1, 1].legend(loc="upper right", fontsize=8)

    print(
        f"[Post-Warmup Window] Train {train_name}: {s_tr*dt_tr:.2f}–{e_tr*dt_tr:.2f}s | "
        f"win NRMSE={tr_win_nrmse*100:.2f}% (fixed={USE_FIXED_WARMUP_WINDOW}, locked={locked_tr}, peak_roll={roll_tr_peak:.1f}%)"
    )
    print(
        f"[Post-Warmup Window] Test  {test_name}: {s_te*dt_te:.2f}–{e_te*dt_te:.2f}s | "
        f"win NRMSE={te_win_nrmse*100:.2f}% (fixed={USE_FIXED_WARMUP_WINDOW}, locked={locked_te}, peak_roll={roll_te_peak:.1f}%)"
    )

    fig.tight_layout()
    if save_plots:
        out_path = out_dir / f"rollout_{test_name.replace('surge_', '')}_{param_str}.pdf"
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
        print(f"[+] Rollout plot saved to: {out_path.resolve()}")
    return fig


def _select_case_by_name(cases: list, requested_name: str, label: str) -> dict:
    matches = [c for c in cases if c["name"] == requested_name]
    if not matches:
        available = [c["name"] for c in cases]
        raise ValueError(f"{label} '{requested_name}' not found. Available: {available}")
    return matches[0]


# ==============================================================================
# 4. MAIN PIPELINE (1-RUN SANITY, 2-TRAIN/1-TEST, OR MULTI-RUN SPLIT)
# ==============================================================================
def main():
    if not DATA_FLAGS.get("surge_data", False) or not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Surge data folder not found or disabled: {DATA_DIR}")

    all_files = sorted(DATA_DIR.glob("*.csv"))
    surge_cases = []
    for p in all_files:
        meta = parse_case(p)
        if meta["motion"] != "surge" or meta["php"] is not None or meta["epsilon"] is None:
            continue
        eps = meta["epsilon"]
        if not INCLUDE_ALL_RUNS:
            if MIN_EPSILON is not None and eps < MIN_EPSILON:
                continue
            if MAX_EPSILON is not None and eps > MAX_EPSILON:
                continue
        surge_cases.append(meta)

    if len(surge_cases) < 1:
        raise ValueError("No surge runs found after screening.")

    train_inps, train_targs, train_t_rels, train_run_ids = [], [], [], []
    val_inps, val_targs, val_t_rels, val_run_ids = [], [], [], []
    dt_ref = None

    if SINGLE_RUN_SANITY_CHECK:
        chosen_case = (
            _select_case_by_name(surge_cases, SINGLE_RUN_NAME, "SINGLE_RUN_NAME")
            if SINGLE_RUN_NAME is not None
            else surge_cases[0]
        )
        train_cases = [chosen_case]
        test_case = chosen_case

        t_arr, dt, inp, targ = load_and_preprocess_surge_fx(
            chosen_case["path"], apply_filter=True, excitation_freq=chosen_case["frequency"]
        )
        t_rel = (t_arr - t_arr[0]).astype(np.float32)
        dt_ref = dt
        train_inps.append(inp)
        train_targs.append(targ)
        train_t_rels.append(t_rel)
        train_run_ids.append(0)
        val_inps.append(inp)
        val_targs.append(targ)
        val_t_rels.append(t_rel)
        val_run_ids.append(0)
        print(f"[!] 1-RUN SANITY CHECK ACTIVE: training & evaluating on SAME run '{chosen_case['name']}'")

    elif TWO_RUN_TRAIN_ONE_TEST:
        if len(surge_cases) < 3:
            raise ValueError(f"Need at least 3 screened surge runs for 2-train / 1-test, got {len(surge_cases)}.")

        explicit_train_names = [n for n in TRAIN_RUN_NAMES if n is not None]
        if len(explicit_train_names) == 2:
            train_cases = [
                _select_case_by_name(surge_cases, explicit_train_names[0], "TRAIN_RUN_NAMES[0]"),
                _select_case_by_name(surge_cases, explicit_train_names[1], "TRAIN_RUN_NAMES[1]"),
            ]
            if train_cases[0]["name"] == train_cases[1]["name"]:
                raise ValueError("TRAIN_RUN_NAMES must contain two distinct runs.")
            used_names = {c["name"] for c in train_cases}
            remaining = [c for c in surge_cases if c["name"] not in used_names]
            if not remaining:
                raise ValueError("No remaining surge run available for testing.")
            test_case = (
                _select_case_by_name(remaining, TEST_RUN_NAME, "TEST_RUN_NAME")
                if TEST_RUN_NAME is not None
                else remaining[-1]
            )
        elif len(explicit_train_names) == 0:
            if TEST_RUN_NAME is not None:
                test_case = _select_case_by_name(surge_cases, TEST_RUN_NAME, "TEST_RUN_NAME")
                remaining = [c for c in surge_cases if c["name"] != test_case["name"]]
                if len(remaining) < 2:
                    raise ValueError("Need at least 2 other surge runs for training.")
                train_cases = [remaining[0], remaining[-1]]
            else:
                train_cases = [surge_cases[0], surge_cases[len(surge_cases) // 2]]
                used_names = {c["name"] for c in train_cases}
                test_case = next(c for c in reversed(surge_cases) if c["name"] not in used_names)
        else:
            raise ValueError("Set both entries in TRAIN_RUN_NAMES or leave both as None for automatic selection.")

        for r_idx, c in enumerate(train_cases):
            t_arr, dt, inp, targ = load_and_preprocess_surge_fx(
                c["path"], apply_filter=True, excitation_freq=c["frequency"]
            )
            t_rel = (t_arr - t_arr[0]).astype(np.float32)
            if dt_ref is None:
                dt_ref = dt
            split_idx = int(len(inp) * TRAIN_VAL_RUN_SPLIT)
            train_inps.append(inp[:split_idx])
            train_targs.append(targ[:split_idx])
            train_t_rels.append(t_rel[:split_idx])
            train_run_ids.append(r_idx)
            val_inps.append(inp[split_idx:])
            val_targs.append(targ[split_idx:])
            val_t_rels.append(t_rel[split_idx:])  # Continuous run time across Train -> Val
            val_run_ids.append(r_idx)

        print(f"[+] 2-RUN TRAIN / 1-RUN TEST ACTIVE: train={[c['name'] for c in train_cases]} | test='{test_case['name']}'")

    else:
        if len(surge_cases) < 2:
            raise ValueError("Need at least 2 surge runs for train/test split.")
        if TEST_SELECTION == "middle":
            test_idx = len(surge_cases) // 2
        elif TEST_SELECTION == "last":
            test_idx = len(surge_cases) - 1
        else:
            raise ValueError(f"Unknown TEST_SELECTION: '{TEST_SELECTION}'. Use 'middle' or 'last'.")

        test_case = surge_cases[test_idx]
        train_cases = [c for i, c in enumerate(surge_cases) if i != test_idx]

        for r_idx, c in enumerate(train_cases):
            t_arr, dt, inp, targ = load_and_preprocess_surge_fx(
                c["path"], apply_filter=True, excitation_freq=c["frequency"]
            )
            t_rel = (t_arr - t_arr[0]).astype(np.float32)
            if dt_ref is None:
                dt_ref = dt
            split_idx = int(len(inp) * SPLIT_RATIO)
            train_inps.append(inp[:split_idx])
            train_targs.append(targ[:split_idx])
            train_t_rels.append(t_rel[:split_idx])
            train_run_ids.append(r_idx)
            val_inps.append(inp[split_idx:])
            val_targs.append(targ[split_idx:])
            val_t_rels.append(t_rel[split_idx:])  # Continuous run time across Train -> Val
            val_run_ids.append(r_idx)

    dt_val = dt_ref if dt_ref is not None else 0.01
    fs_val = 1.0 / dt_val
    win_sec = SEQ_LEN * dt_val
    print(
        f"[+] fs = {fs_val:.1f} Hz (dt = {dt_val:.6f} s) | SEQ_LEN = {SEQ_LEN} -> window = {win_sec:.4f} s | "
        f"INPUT_DIM = {INPUT_DIM} (sin(2*pi*f*t)={'ON' if INCLUDE_EXCITATION_SINE else 'OFF'}) | "
        f"RotorClock={'ON' if INCLUDE_ROTOR_CLOCK else 'OFF'} (H={ROTOR_HARMONICS}) | {NUM_LAYERS}L"
    )
    print(f"[+] Full-sequence target shape per sample: ({SEQ_LEN}, {OUTPUT_DIM}) | Loss skip: {SEQ_TRAN_SKIP}")
    print(f"[+] Train runs ({len(train_cases)}): {[c['name'] for c in train_cases]}")
    print(f"[+] Rollout run: {test_case['name']}")

    X_cat = np.vstack(train_inps)
    Y_cat = np.vstack(train_targs)
    mean_x = np.mean(X_cat, axis=0)
    std_x = np.std(X_cat, axis=0) + 1e-8
    mean_y = np.mean(Y_cat, axis=0)
    std_y = np.std(Y_cat, axis=0) + 1e-8
    print(f"[+] mean_x: {mean_x} | std_x: {std_x}")
    print(f"[+] mean_y: {mean_y} | std_y: {std_y}")

    def make_fullseq_windows(inp_list, targ_list, t_list, r_list):
        xs, ys, ts, rs = [], [], [], []
        for inp, targ, tr, rid in zip(inp_list, targ_list, t_list, r_list):
            xn = (inp - mean_x) / std_x
            yn = (targ - mean_y) / std_y
            n = len(xn)
            if n < SEQ_LEN:
                continue
            starts = np.arange(0, n - SEQ_LEN + 1, STRIDE)
            idx = starts[:, None] + np.arange(SEQ_LEN)
            xs.append(torch.from_numpy(xn[idx]))
            ys.append(torch.from_numpy(yn[idx]))
            ts.append(torch.from_numpy(tr[idx].astype(np.float32)))
            rs.append(torch.full((len(starts),), int(rid), dtype=torch.long))
        if not xs:
            raise ValueError(f"No windows created: check SEQ_LEN={SEQ_LEN} against run lengths.")
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ts, dim=0), torch.cat(rs, dim=0)

    X_tr, Y_tr, T_tr, R_tr = make_fullseq_windows(train_inps, train_targs, train_t_rels, train_run_ids)
    X_va, Y_va, T_va, R_va = make_fullseq_windows(val_inps, val_targs, val_t_rels, val_run_ids)
    train_loader = DataLoader(SubsequenceDataset(X_tr, Y_tr, T_tr, R_tr), batch_size=BATCH_SIZE, shuffle=True)

    model = SurgeThrustFullSeqLSTM().to(DEVICE)
    clock = None
    if INCLUDE_ROTOR_CLOCK:
        f_init, t_mids, phi_inits = estimate_clock_init_from_fx(train_t_rels, train_targs)
        print(
            f"[+] Clock init from train Fx only: f_1P={f_init:.5f} Hz | "
            f"phi_0(deg)={[round(float(np.rad2deg(p)), 1) for p in phi_inits]}"
        )
        clock = LearnableRotorClock(
            num_runs=len(train_cases),
            t_mids=t_mids,
            f_init=f_init,
            phi_inits=phi_inits,
            harmonics=ROTOR_HARMONICS,
            shared_f1p=GLOBAL_SHARED_F1P,
        ).to(DEVICE)

    def load_saved_checkpoint():
        ckpt = torch.load(MODEL_CHECKPOINT, map_location=DEVICE, weights_only=True)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if clock is not None and ckpt.get("clock") is not None:
                clock.load_state_dict(ckpt["clock"])
        else:
            model.load_state_dict(ckpt)

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    best_ep = 0
    best_val = float("inf")

    if MODEL_CHECKPOINT.exists() and not FORCE_RETRAIN:
        load_saved_checkpoint()
        if HISTORY_CHECKPOINT.exists():
            history = torch.load(HISTORY_CHECKPOINT, weights_only=False)
            best_ep = history.get("best_epoch", 0)
            best_val = history.get("best_val_loss", float("inf"))
    else:
        criterion = nn.MSELoss()
        if clock is not None:
            lstm_params = [p for n, p in model.named_parameters() if n != "rot_base"]
            optimizer = torch.optim.Adam([
                {"params": lstm_params,      "lr": LEARNING_RATE},
                {"params": [model.rot_base], "lr": ROT_BASE_LR},
                {"params": [clock.phi_0],    "lr": CLOCK_LR_PHI},
                {"params": [clock.f_1p],     "lr": CLOCK_LR_F1P},
            ])
            all_params = list(model.parameters()) + list(clock.parameters())
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            all_params = list(model.parameters())

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
        )
        for ep in range(1, EPOCHS + 1):
            model.train()
            if clock is not None:
                clock.train()
            tr_sum = 0.0
            for bx, by, bt, br in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                bt, br = bt.to(DEVICE), br.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                preds, _ = model(bx, clock=clock, t_rel=bt, run_id=br)
                loss = compute_seq_loss(criterion, preds, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP)
                optimizer.step()
                tr_sum += loss.item() * bx.size(0)

            tr_loss = tr_sum / len(X_tr)
            va_preds = predict_chunked(model, X_va, clock=clock, T_cpu=T_va, R_cpu=R_va, chunk_size=EVAL_CHUNK_SIZE)
            va_loss = compute_seq_loss(criterion, va_preds, Y_va).item()
            scheduler.step(va_loss)

            history["epoch"].append(ep)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)

            if va_loss < best_val:
                best_val = va_loss
                best_ep = ep
                if SAVE_MODELS:
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"model": model.state_dict(), "clock": clock.state_dict() if clock is not None else None},
                        MODEL_CHECKPOINT,
                    )

            if ep == 1 or ep % 10 == 0 or ep == EPOCHS:
                clk_str = ""
                if clock is not None:
                    f_vals = [round(float(v), 5) for v in clock.f_1p.detach().cpu().tolist()]
                    p_vals = [round(float(np.rad2deg(v)), 1) for v in clock.phi_0.detach().cpu().tolist()]
                    clk_str = f" | f1P={f_vals} phi0={p_vals}"
                print(f"  Epoch [{ep:3d}/{EPOCHS}] | Train MSE: {tr_loss:.6f} | Val MSE: {va_loss:.6f}{clk_str}")

        history["best_epoch"] = best_ep
        history["best_val_loss"] = best_val
        if SAVE_MODELS:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(history, HISTORY_CHECKPOINT)
            if RELOAD_BEST_CHECKPOINT and MODEL_CHECKPOINT.exists():
                load_saved_checkpoint()
                print(f"[+] Reloaded best checkpoint (epoch {best_ep}, Val MSE={best_val:.6f}).")

    f1p_learned = float(clock.f_1p.mean().item()) if clock is not None else None
    if clock is not None:
        print(
            f"[+] Clock @ eval -> f_1P={[round(float(v), 5) for v in clock.f_1p.detach().cpu().tolist()]} Hz | "
            f"phi_0={[round(float(np.rad2deg(v)), 1) for v in clock.phi_0.detach().cpu().tolist()]} deg"
        )

    rollout_step = max(1, STRIDE)

    # 1. Verify fit on training run(s): full run + separate Train/Val slices
    train_rollouts = []
    first_tr_true, first_tr_pred = None, None
    for r_idx, c in enumerate(train_cases):
        t_tr_arr, dt_tr, tr_inp, tr_targ = load_and_preprocess_surge_fx(
            c["path"], apply_filter=True, excitation_freq=c["frequency"]
        )
        t_tr_rel = (t_tr_arr - t_tr_arr[0]).astype(np.float32)
        res = rollout_full_sequence_run(
            model,
            (tr_inp - mean_x) / std_x,
            (tr_targ - mean_y) / std_y,
            mean_y,
            std_y,
            t_rel=t_tr_rel,
            clock=clock,
            run_id_val=r_idx,
            rollout_stride=rollout_step,
            warmup_skip=ROLLOUT_WARMUP_SKIP,
        )
        if res is not None:
            t_f, p_f, n_err = res
            early_err, late_err = compute_early_late_nrmse(t_f, p_f, dt_tr, split_sec=EARLY_SPLIT_SEC)
            train_rollouts.append((c["name"], t_f, p_f, n_err, early_err, late_err))
            if first_tr_true is None:
                first_tr_true, first_tr_pred = t_f, p_f

        tr_slice_res = rollout_full_sequence_run(
            model, (train_inps[r_idx] - mean_x) / std_x, (train_targs[r_idx] - mean_y) / std_y,
            mean_y, std_y, t_rel=train_t_rels[r_idx], clock=clock, run_id_val=r_idx,
            rollout_stride=rollout_step, warmup_skip=ROLLOUT_WARMUP_SKIP,
        )
        va_slice_res = rollout_full_sequence_run(
            model, (val_inps[r_idx] - mean_x) / std_x, (val_targs[r_idx] - mean_y) / std_y,
            mean_y, std_y, t_rel=val_t_rels[r_idx], clock=clock, run_id_val=r_idx,
            rollout_stride=rollout_step, warmup_skip=ROLLOUT_WARMUP_SKIP,
        ) if not SINGLE_RUN_SANITY_CHECK else None
        if tr_slice_res is not None and va_slice_res is not None:
            print(
                f"[Train/Val Split] {c['name']:26s} | Train NRMSE: {tr_slice_res[2]*100:.2f}% | "
                f"Val NRMSE: {va_slice_res[2]*100:.2f}%"
            )

    for name, _, _, n_err, early_err, late_err in train_rollouts:
        print(
            f"[Train Rollout]   {name:26s} | Fx NRMSE: {n_err * 100:.2f}% "
            f"(early 0-{EARLY_SPLIT_SEC:g}s: {early_err * 100:.2f}% | late: {late_err * 100:.2f}%)"
        )

    # 2. Evaluate rollout on test run (reports both Kin-Only & causal 5s phi_0 lock when clock is ON)
    t_te_arr, dt_te, te_inp, te_targ = load_and_preprocess_surge_fx(
        test_case["path"], apply_filter=True, excitation_freq=test_case["frequency"]
    )
    t_te_rel = (t_te_arr - t_te_arr[0]).astype(np.float32)
    te_inp_scaled = (te_inp - mean_x) / std_x
    te_targ_scaled = (te_targ - mean_y) / std_y

    if clock is not None and not SINGLE_RUN_SANITY_CHECK:
        _, _, te_nrmse_kin = rollout_full_sequence_run(
            model, te_inp_scaled, te_targ_scaled, mean_y, std_y,
            t_rel=t_te_rel, clock=clock, use_rotor_branch=False,
            rollout_stride=rollout_step, warmup_skip=ROLLOUT_WARMUP_SKIP,
        )
        print(f"[Test Kin-Only]   {test_case['name']:26s} | Open-Loop Fx NRMSE: {te_nrmse_kin * 100:.2f}%")
        f_lock, phi_lock, used_sec = lock_test_phase_causal(
            model, clock, te_inp_scaled, te_targ_scaled, t_te_rel, dt_te, lock_sec=TEST_PHASE_LOCK_SEC
        )
        print(
            f"[Causal Lock]     {test_case['name']:26s} | f_1P={f_lock:.5f} Hz | "
            f"phi_0={np.rad2deg(phi_lock):+.1f} deg (first {used_sec:.2f}s of Fx)"
        )
        te_true, te_pred, te_nrmse = rollout_full_sequence_run(
            model, te_inp_scaled, te_targ_scaled, mean_y, std_y,
            t_rel=t_te_rel, clock=clock, use_rotor_branch=True,
            fixed_f1p=f_lock, fixed_phi0=phi_lock, fixed_tmid=0.0,
            rollout_stride=rollout_step, warmup_skip=ROLLOUT_WARMUP_SKIP,
        )
    else:
        te_true, te_pred, te_nrmse = rollout_full_sequence_run(
            model, te_inp_scaled, te_targ_scaled, mean_y, std_y,
            t_rel=t_te_rel, clock=clock, run_id_val=0 if clock is not None else None,
            rollout_stride=rollout_step, warmup_skip=ROLLOUT_WARMUP_SKIP,
        )

    te_early, te_late = compute_early_late_nrmse(te_true, te_pred, dt_te, split_sec=EARLY_SPLIT_SEC)
    print(
        f"[Test Rollout]    {test_case['name']:26s} | Fx NRMSE: {te_nrmse * 100:.2f}% "
        f"(early 0-{EARLY_SPLIT_SEC:g}s: {te_early * 100:.2f}% | late: {te_late * 100:.2f}%)"
    )

    param_str = f"{NUM_LAYERS}L_ep{len(history.get('epoch', [])) or EPOCHS}"
    figs_to_show = []

    if PLOT_CONVERGENCE:
        fig_loss = plot_convergence_profile(history, OUTPUT_DIR, param_str, save_plots=SAVE_PLOTS)
        if fig_loss is not None:
            figs_to_show.append(fig_loss)

    if PLOT_ROLLOUT:
        fig_r = plot_rollout_with_steady_window(
            train_name=train_cases[0]["name"],
            tr_true=first_tr_true,
            tr_pred=first_tr_pred,
            tr_nrmse=train_rollouts[0][3],
            dt_tr=dt_val,
            test_name=test_case["name"],
            te_true=te_true,
            te_pred=te_pred,
            te_nrmse=te_nrmse,
            dt_te=dt_te,
            out_dir=OUTPUT_DIR,
            param_str=param_str,
            save_plots=SAVE_PLOTS,
        )
        figs_to_show.append(fig_r)

    if PLOT_INPUT_CHECK:
        t_diag, _, raw_diag_inp, _ = load_and_preprocess_surge_fx(
            test_case["path"],
            apply_filter=False,
            decimate_to_target=ENABLE_DECIMATE,
            excitation_freq=test_case["frequency"],
        )
        n_min = min(len(t_diag), len(raw_diag_inp), len(te_inp_scaled))
        fig_diag = plot_input_channel_check(
            case_name=test_case["name"],
            t_diag=t_diag[:n_min],
            raw_inp=raw_diag_inp[:n_min],
            scaled_inp=te_inp_scaled[:n_min],
            out_dir=OUTPUT_DIR,
            param_str=param_str,
            save_plots=SAVE_PLOTS,
        )
        if fig_diag is not None:
            figs_to_show.append(fig_diag)

    if PLOT_RESULT_SPECTRUM:
        fig_spec = plot_result_spectrum(
            case_meta=test_case,
            dt=dt_te,
            true_fx=te_true,
            pred_fx=te_pred,
            nrmse=te_nrmse,
            out_dir=OUTPUT_DIR,
            param_str=param_str,
            f_1p_ref=f1p_learned,
            save_plots=SAVE_PLOTS,
        )
        if fig_spec is not None:
            figs_to_show.append(fig_spec)

    if PLOT_BEFORE_AFTER_DIAG:
        t_raw, dt_raw, _, raw_targ_full = load_and_preprocess_surge_fx(
            test_case["path"],
            apply_filter=False,
            decimate_to_target=False,
            excitation_freq=test_case["frequency"],
        )
        raw_fx_fluct = raw_targ_full[:, 0] * Q_DYN_THRUST
        fig_ba = plot_before_after_timeseries_and_spectra(
            case_meta=test_case,
            raw_time=t_raw,
            raw_dt=dt_raw,
            raw_targ_fx=raw_fx_fluct,
            proc_dt=dt_te,
            proc_true_fx=te_true,
            proc_pred_fx=te_pred,
            out_dir=OUTPUT_DIR,
            param_str=param_str,
            f_1p_ref=f1p_learned,
            save_plots=SAVE_PLOTS,
        )
        if fig_ba is not None:
            figs_to_show.append(fig_ba)

    if SHOW_PLOTS:
        plt.show()
    else:
        for fg in figs_to_show:
            plt.close(fg)


if __name__ == "__main__":
    main()