"""
NETTUNO Experiment 1: Square-One Surge LSTM (Full-Sequence Target, 1 Output: Fx / C_T)
FLOW Research Group - VUB / ULB (BRUFACE)

Baseline pipeline on pure surge runs using full-sequence targets:
- Inputs: [xi(t), epsilon(t)] + optional sin(2*pi*f_e*t) excitation clock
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
TRAIN_RUN_NAMES = ["surge_F1d0_A0d016", "surge_F1d0_A0d048"]   # Same-frequency 1.0 Hz bracketed pair
TEST_RUN_NAME = "surge_F1d0_A0d032"                            # e.g. "surge_F2d0_A0d048", or None to auto-pick
TRAIN_VAL_RUN_SPLIT = 0.75                                     # Fraction of each train run used for train vs. val

# Optional excitation sine input: sin(2 * pi * f_e * t)
INCLUDE_EXCITATION_SINE = True
EARLY_SPLIT_SEC = 1.5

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
ROTOR_RPM = 240.0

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

# Output directory under ...\Plots\<script_name>
if SINGLE_RUN_SANITY_CHECK:
    _mode_tag = "1run_sanity"
elif TWO_RUN_TRAIN_ONE_TEST:
    _mode_tag = "2train_1test"
else:
    _mode_tag = TEST_SELECTION
_eps_tag = "all" if INCLUDE_ALL_RUNS else f"eps{MIN_EPSILON or 0:g}-{MAX_EPSILON or 'inf'}"
_fs_tag = f"fs{int(round(TARGET_FS))}" if ENABLE_DECIMATE else "fs_raw"
_sin_tag = "sin2pif" if INCLUDE_EXCITATION_SINE else "nosin"
_win_tag = f"fixed{FIXED_WARMUP_SEC:g}s" if USE_FIXED_WARMUP_WINDOW else "adapt"
_test_tag = TEST_RUN_NAME if TEST_RUN_NAME else "auto"
_run_tag = (
    f"surge_Fx_fullseq_{_fs_tag}_seq{SEQ_LEN}_stride{STRIDE}_"
    f"{FILTER_TYPE.lower()}_{NUM_LAYERS}L_{_sin_tag}_{_win_tag}_{_mode_tag}_{_eps_tag}_train1Hz_test_{_test_tag}"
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
    def __init__(self, X: torch.Tensor, Y: torch.Tensor):
        self.X = X
        self.Y = Y

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class SurgeThrustFullSeqLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        dense1_dim: int = DENSE1_DIM,
        output_dim: int = OUTPUT_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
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

    def forward(self, x, states=None):
        seq_out, states = self.lstm(x, states)
        feat = self.act1(self.fc1(seq_out))
        y_seq_pred = self.fc_out(feat)
        return y_seq_pred, states


def compute_seq_loss(criterion: nn.Module, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    skip = min(max(SEQ_TRAN_SKIP, 0), preds.size(1) - 1)
    return criterion(preds[:, skip:, :], targets[:, skip:, :])


def predict_chunked(model: nn.Module, X_cpu: torch.Tensor, chunk_size: int = EVAL_CHUNK_SIZE) -> torch.Tensor:
    model.eval()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    preds = []
    with torch.no_grad():
        for i in range(0, X_cpu.size(0), chunk_size):
            bx = X_cpu[i : i + chunk_size].to(DEVICE, non_blocking=True)
            out, _ = model(bx)
            preds.append(out.cpu())
            del bx, out
    return torch.cat(preds, dim=0)


def rollout_full_sequence_run(
    model: nn.Module,
    inp_scaled: np.ndarray,
    targ_scaled: np.ndarray,
    mean_y: np.ndarray,
    std_y: np.ndarray,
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
    pred_wins = predict_chunked(model, X_seq, chunk_size=EVAL_CHUNK_SIZE).numpy()[:, :, 0]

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
        ax_conv.plot(epochs_arr, history["val_loss"], color="#d95f02", lw=1.4, linestyle="--", label="Val MSE (Pooled)")
    val_by_run = history.get("val_loss_by_run", {})
    palette = ["#2b8cbe", "#756bb1", "#31a354", "#e7298a"]
    for idx, (run_name, vals) in enumerate(val_by_run.items()):
        if len(vals) == len(epochs_arr):
            ax_conv.plot(
                epochs_arr,
                vals,
                lw=1.15,
                alpha=0.85,
                color=palette[idx % len(palette)],
                label=f"Val MSE ({run_name})",
            )
    ax_conv.set_xlabel("Epoch", fontsize=10, weight="normal")
    ax_conv.set_ylabel("Loss (MSE, Normalized $\\Delta C_T$)", fontsize=10, weight="normal")
    ax_conv.set_title(
        f"LSTM Error Convergence Profile ({len(epochs_arr)} Epochs, Stride {STRIDE}, Seq {SEQ_LEN})",
        fontsize=11,
        weight="bold",
    )
    ax_conv.grid(True, linestyle=":", alpha=0.5)
    ax_conv.legend(loc="upper right", fontsize=8)
    fig_conv.tight_layout()
    if save_plots:
        out_path = out_dir / f"error_convergence_{param_str}.pdf"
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
        out_path = out_dir / f"input_channels_check_{param_str}.pdf"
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
    for f_ref, lbl in ((ROTOR_RPM / 60.0, "1P"), (3.0 * ROTOR_RPM / 60.0, "3P")):
        if f_ref <= max_f:
            ax.axvline(f_ref, color="gray", linestyle=":", linewidth=0.9, alpha=0.8, label=lbl)

    ax.set_xlim(0.0, max_f)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("FFT Amplitude [N]")
    ax.set_title(f"Rollout Spectrum — {case_meta['name']} (NRMSE={nrmse*100:.1f}%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    fig.tight_layout()
    if save_plots:
        out_path = out_dir / f"spectrum_surge_fx_{case_meta['name']}_{param_str}.pdf"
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
    for f_ref in (ROTOR_RPM / 60.0, 2.0 * ROTOR_RPM / 60.0, 3.0 * ROTOR_RPM / 60.0):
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
        out_path = out_dir / f"before_after_fx_{case_meta['name']}_{param_str}.pdf"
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
        out_path = out_dir / f"rollout_surge_fx_fullseq_{test_name}_{param_str}.pdf"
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

    train_inps, train_targs, val_inps, val_targs = [], [], [], []
    val_case_names = []
    dt_ref = None

    if SINGLE_RUN_SANITY_CHECK:
        chosen_case = (
            _select_case_by_name(surge_cases, SINGLE_RUN_NAME, "SINGLE_RUN_NAME")
            if SINGLE_RUN_NAME is not None
            else surge_cases[0]
        )
        train_cases = [chosen_case]
        test_case = chosen_case

        _, dt, inp, targ = load_and_preprocess_surge_fx(
            chosen_case["path"], apply_filter=True, excitation_freq=chosen_case["frequency"]
        )
        dt_ref = dt
        train_inps.append(inp)
        train_targs.append(targ)
        val_inps.append(inp)
        val_targs.append(targ)
        val_case_names.append(chosen_case["name"])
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

        for c in train_cases:
            _, dt, inp, targ = load_and_preprocess_surge_fx(
                c["path"], apply_filter=True, excitation_freq=c["frequency"]
            )
            if dt_ref is None:
                dt_ref = dt
            split_idx = int(len(inp) * TRAIN_VAL_RUN_SPLIT)
            train_inps.append(inp[:split_idx])
            train_targs.append(targ[:split_idx])
            val_inps.append(inp[split_idx:])
            val_targs.append(targ[split_idx:])
            val_case_names.append(c["name"])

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

        for c in train_cases:
            _, dt, inp, targ = load_and_preprocess_surge_fx(
                c["path"], apply_filter=True, excitation_freq=c["frequency"]
            )
            if dt_ref is None:
                dt_ref = dt
            split_idx = int(len(inp) * SPLIT_RATIO)
            train_inps.append(inp[:split_idx])
            train_targs.append(targ[:split_idx])
            val_inps.append(inp[split_idx:])
            val_targs.append(targ[split_idx:])
            val_case_names.append(c["name"])

    dt_val = dt_ref if dt_ref is not None else 0.01
    fs_val = 1.0 / dt_val
    win_sec = SEQ_LEN * dt_val
    print(
        f"[+] fs = {fs_val:.1f} Hz (dt = {dt_val:.6f} s) | SEQ_LEN = {SEQ_LEN} -> window = {win_sec:.4f} s | "
        f"INPUT_DIM = {INPUT_DIM} (sin(2*pi*f*t)={'ON' if INCLUDE_EXCITATION_SINE else 'OFF'}) | {NUM_LAYERS}L"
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

    def make_single_run_windows(inp, targ):
        xn = (inp - mean_x) / std_x
        yn = (targ - mean_y) / std_y
        n = len(xn)
        if n < SEQ_LEN:
            return None, None
        starts = np.arange(0, n - SEQ_LEN + 1, STRIDE)
        idx = starts[:, None] + np.arange(SEQ_LEN)
        return torch.from_numpy(xn[idx]), torch.from_numpy(yn[idx])

    def make_fullseq_windows(inp_list, targ_list):
        xs, ys = [], []
        for inp, targ in zip(inp_list, targ_list):
            xw, yw = make_single_run_windows(inp, targ)
            if xw is not None:
                xs.append(xw)
                ys.append(yw)
        if not xs:
            raise ValueError(f"No windows created: check SEQ_LEN={SEQ_LEN} against run lengths.")
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    X_tr, Y_tr = make_fullseq_windows(train_inps, train_targs)
    val_runs = []
    for run_name, v_inp, v_targ in zip(val_case_names, val_inps, val_targs):
        xw, yw = make_single_run_windows(v_inp, v_targ)
        if xw is not None:
            val_runs.append((run_name, xw, yw))
    if not val_runs:
        raise ValueError(f"No validation windows created: check SEQ_LEN={SEQ_LEN} against val slice lengths.")

    X_va = torch.cat([item[1] for item in val_runs], dim=0)
    Y_va = torch.cat([item[2] for item in val_runs], dim=0)
    print(
        f"[+] Window counts -> X_tr: {X_tr.shape} | X_va (pooled): {X_va.shape} | "
        f"per-run val: {[(name, int(xw.size(0))) for name, xw, _ in val_runs]}"
    )

    train_loader = DataLoader(SubsequenceDataset(X_tr, Y_tr), batch_size=BATCH_SIZE, shuffle=True)

    model = SurgeThrustFullSeqLSTM().to(DEVICE)
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_loss_by_run": {name: [] for name, _, _ in val_runs},
    }

    best_ep = 0
    best_val = float("inf")
    best_per_run_val = {}

    if MODEL_CHECKPOINT.exists() and not FORCE_RETRAIN:
        model.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=DEVICE))
        if HISTORY_CHECKPOINT.exists():
            history = torch.load(HISTORY_CHECKPOINT)
    else:
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
        )
        for ep in range(1, EPOCHS + 1):
            model.train()
            tr_sum = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                preds, _ = model(bx)
                loss = compute_seq_loss(criterion, preds, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                tr_sum += loss.item() * bx.size(0)

            tr_loss = tr_sum / len(X_tr)
            per_run_val = {}
            va_weighted_sum = 0.0
            va_total_n = 0
            for run_name, xw, yw in val_runs:
                run_preds = predict_chunked(model, xw, chunk_size=EVAL_CHUNK_SIZE)
                run_loss = compute_seq_loss(criterion, run_preds, yw).item()
                per_run_val[run_name] = run_loss
                history["val_loss_by_run"][run_name].append(run_loss)
                va_weighted_sum += run_loss * xw.size(0)
                va_total_n += xw.size(0)

            va_loss = va_weighted_sum / max(va_total_n, 1)
            scheduler.step(va_loss)

            history["epoch"].append(ep)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)

            if va_loss < best_val:
                best_val = va_loss
                best_ep = ep
                best_per_run_val = dict(per_run_val)
                if SAVE_MODELS:
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), MODEL_CHECKPOINT)

            if ep == 1 or ep % 10 == 0 or ep == EPOCHS:
                run_str = " | ".join(f"{k}: {v:.6f}" for k, v in per_run_val.items())
                print(
                    f"  Epoch [{ep:3d}/{EPOCHS}] | Train MSE: {tr_loss:.6f} | "
                    f"Val MSE (pooled): {va_loss:.6f} | {run_str}"
                )

        history["best_epoch"] = best_ep
        history["best_val_loss"] = best_val
        history["best_val_loss_by_run"] = best_per_run_val
        if SAVE_MODELS:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(history, HISTORY_CHECKPOINT)

    if best_ep > 0:
        best_run_str = ", ".join(f"{k}: {v:.6f}" for k, v in best_per_run_val.items())
        print(f"[+] Best checkpoint saved at epoch {best_ep} | best Val MSE = {best_val:.6f} ({best_run_str})")
    if history.get("val_loss_by_run"):
        final_run_str = ", ".join(f"{k}: {v[-1]:.6f}" for k, v in history["val_loss_by_run"].items() if v)
        print(f"[+] Final epoch per-run Val MSE -> {final_run_str}")

    rollout_step = max(1, STRIDE)

    # 1. Verify fit on training run(s) + early/late NRMSE split
    train_rollouts = []
    first_tr_true, first_tr_pred = None, None
    for c in train_cases:
        _, dt_tr, tr_inp, tr_targ = load_and_preprocess_surge_fx(
            c["path"], apply_filter=True, excitation_freq=c["frequency"]
        )
        res = rollout_full_sequence_run(
            model,
            (tr_inp - mean_x) / std_x,
            (tr_targ - mean_y) / std_y,
            mean_y,
            std_y,
            rollout_stride=rollout_step,
            warmup_skip=ROLLOUT_WARMUP_SKIP,
        )
        if res is not None:
            t_f, p_f, n_err = res
            early_err, late_err = compute_early_late_nrmse(t_f, p_f, dt_tr, split_sec=EARLY_SPLIT_SEC)
            train_rollouts.append((c["name"], t_f, p_f, n_err, early_err, late_err))
            if first_tr_true is None:
                first_tr_true, first_tr_pred = t_f, p_f

    for name, _, _, n_err, early_err, late_err in train_rollouts:
        print(
            f"[Train Rollout] {name:28s} | Fx NRMSE: {n_err * 100:.2f}% "
            f"(early 0-{EARLY_SPLIT_SEC:g}s: {early_err * 100:.2f}% | late: {late_err * 100:.2f}%)"
        )

    # 2. Evaluate rollout on test run
    _, dt_te, te_inp, te_targ = load_and_preprocess_surge_fx(
        test_case["path"], apply_filter=True, excitation_freq=test_case["frequency"]
    )
    te_inp_scaled = (te_inp - mean_x) / std_x
    te_true, te_pred, te_nrmse = rollout_full_sequence_run(
        model,
        te_inp_scaled,
        (te_targ - mean_y) / std_y,
        mean_y,
        std_y,
        rollout_stride=rollout_step,
        warmup_skip=ROLLOUT_WARMUP_SKIP,
    )
    te_early, te_late = compute_early_late_nrmse(te_true, te_pred, dt_te, split_sec=EARLY_SPLIT_SEC)
    print(
        f"[Test Rollout]  {test_case['name']:28s} | Fx NRMSE: {te_nrmse * 100:.2f}% "
        f"(early 0-{EARLY_SPLIT_SEC:g}s: {te_early * 100:.2f}% | late: {te_late * 100:.2f}%)"
    )

    param_str = f"{NUM_LAYERS}L_{_sin_tag}_{_win_tag}_ep{len(history.get('epoch', [])) or EPOCHS}_stride{STRIDE}_seq{SEQ_LEN}"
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