"""
NETTUNO Experiment 1: Square-One Surge LSTM (Full-Sequence Target, 1 Output: Fx / C_T)
FLOW Research Group - VUB / ULB (BRUFACE)

Baseline pipeline on pure surge runs using full-sequence targets:
- Inputs: [xi(t), epsilon(t)] only (no My-derived azimuth features)
- Target: Full-sequence C_T(t) of shape (N_sub, SEQ_LEN, 1) from zero-mean Fx fluctuations
- Supports 1-run sanity check (train & rollout on the same run) or multi-run train/test split
- Includes Gulliver-style LSTM initialization + prefix warm-up rollout to reduce early damping
- Exports rollout, convergence, input-check, rollout spectrum, and before/after diagnostics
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

# 1-run sanity check mode: trains on ONE run and rolls out on that SAME run
SINGLE_RUN_SANITY_CHECK = True
SINGLE_RUN_NAME = None   # e.g. "surge_F0d5_A0d032", or None to pick the first screened surge run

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
SEQ_TRAN_SKIP = 25          # Initial steps inside each window skipped in loss (0 = all steps)
ROLLOUT_WARMUP_SKIP = 25    # Initial steps inside each window skipped during rollout averaging
ROLLOUT_PREFIX_WARMUP_SEC = 2.0  # Reflect-padded warm-up prefix before t = 0 during rollout
SPLIT_RATIO = 0.80
TEST_SELECTION = "last"     # "middle" or "last" (used when SINGLE_RUN_SANITY_CHECK = False)

# Plot windows & spectrum settings
PLOT_DURATION_SEC = 5.0
DIAG_ZOOM_WINDOW = (0.0, 5.0)       # None for full duration
BEFORE_AFTER_ZOOM_SEC = 5.0
MAX_SPECTRUM_FREQ = 25.0
ROTOR_RPM = 240.0

# Full-sequence 1-output LSTM architecture: (B, SEQ_LEN, 2) -> (B, SEQ_LEN, 1)
INPUT_DIM = 2
OUTPUT_DIM = 1
NUM_LAYERS = 1
HIDDEN_DIM = 64
DENSE1_DIM = 32
DROPOUT = 0.0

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
_mode_tag = "1run_sanity" if SINGLE_RUN_SANITY_CHECK else TEST_SELECTION
_eps_tag = "all" if INCLUDE_ALL_RUNS else f"eps{MIN_EPSILON or 0:g}-{MAX_EPSILON or 'inf'}"
_fs_tag = f"fs{int(round(TARGET_FS))}" if ENABLE_DECIMATE else "fs_raw"
_run_tag = f"surge_Fx_fullseq_{_fs_tag}_seq{SEQ_LEN}_stride{STRIDE}_{FILTER_TYPE.lower()}_{_mode_tag}_{_eps_tag}"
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
    file_path: Path, apply_filter: bool = True, decimate_to_target: bool = ENABLE_DECIMATE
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
    inputs = np.column_stack([xi, epsilon]).astype(np.float32)

    # Zero-mean fluctuations to avoid session-to-session load-cell tare bias
    fx_fluct = fx - np.mean(fx)
    c_t_fluct = (fx_fluct / Q_DYN_THRUST).astype(np.float32)[:, None]
    return time_arr, dt, inputs, c_t_fluct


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
        self._init_gulliver_weights()

    def _init_gulliver_weights(self):
        hidden_size = self.lstm.hidden_size
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
                param.data[hidden_size : 2 * hidden_size].fill_(1.0)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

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


def rollout_full_sequence_run_with_warmup(
    model: nn.Module,
    inp_scaled: np.ndarray,
    targ_scaled: np.ndarray,
    mean_y: np.ndarray,
    std_y: np.ndarray,
    dt: float,
    rollout_stride: int = 1,
    warmup_skip: int = ROLLOUT_WARMUP_SKIP,
    prefix_warmup_sec: float = ROLLOUT_PREFIX_WARMUP_SEC,
):
    T = len(inp_scaled)
    if T < SEQ_LEN:
        return None

    prefix_steps = min(max(0, int(round(prefix_warmup_sec / max(dt, 1e-6)))), max(0, T - 1))
    if prefix_steps > 0:
        prefix = inp_scaled[1 : prefix_steps + 1][::-1].copy()
        if len(prefix) < prefix_steps:
            prefix = np.pad(prefix, ((prefix_steps - len(prefix), 0), (0, 0)), mode="edge")
        inp_pad = np.vstack([prefix, inp_scaled]).astype(np.float32)
    else:
        inp_pad = inp_scaled

    T_pad = len(inp_pad)
    skip = min(max(warmup_skip, 0), SEQ_LEN - 1)
    starts = np.arange(0, T_pad - SEQ_LEN + 1, max(1, rollout_stride))
    idx_mat = starts[:, None] + np.arange(SEQ_LEN)
    X_seq = torch.from_numpy(inp_pad[idx_mat])
    pred_wins = predict_chunked(model, X_seq, chunk_size=EVAL_CHUNK_SIZE).numpy()[:, :, 0]

    sum_preds = np.zeros(T_pad, dtype=np.float64)
    counts = np.zeros(T_pad, dtype=np.float64)

    for w_idx, s in enumerate(starts):
        sum_preds[s + skip : s + SEQ_LEN] += pred_wins[w_idx, skip:]
        counts[s + skip : s + SEQ_LEN] += 1.0

    # Trim back to original [0, T)
    sum_preds = sum_preds[prefix_steps : prefix_steps + T]
    counts = counts[prefix_steps : prefix_steps + T]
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

    # Top row: BEFORE processing (raw)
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

    # Bottom row: AFTER processing + rollout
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


# ==============================================================================
# 4. MAIN PIPELINE (1-RUN SANITY CHECK OR TRAIN/VAL/TEST SPLIT)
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
    dt_ref = None

    if SINGLE_RUN_SANITY_CHECK:
        if SINGLE_RUN_NAME is not None:
            matches = [c for c in surge_cases if c["name"] == SINGLE_RUN_NAME]
            if not matches:
                raise ValueError(f"SINGLE_RUN_NAME '{SINGLE_RUN_NAME}' not found in screened surge runs.")
            chosen_case = matches[0]
        else:
            chosen_case = surge_cases[0]

        train_cases = [chosen_case]
        test_case = chosen_case

        _, dt, inp, targ = load_and_preprocess_surge_fx(chosen_case["path"], apply_filter=True)
        dt_ref = dt
        train_inps.append(inp)
        train_targs.append(targ)
        val_inps.append(inp)
        val_targs.append(targ)
        print(f"[!] 1-RUN SANITY CHECK ACTIVE: training & evaluating on SAME run '{chosen_case['name']}'")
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
            _, dt, inp, targ = load_and_preprocess_surge_fx(c["path"], apply_filter=True)
            if dt_ref is None:
                dt_ref = dt
            split_idx = int(len(inp) * SPLIT_RATIO)
            train_inps.append(inp[:split_idx])
            train_targs.append(targ[:split_idx])
            val_inps.append(inp[split_idx:])
            val_targs.append(targ[split_idx:])

    dt_val = dt_ref if dt_ref is not None else 0.01
    fs_val = 1.0 / dt_val
    win_sec = SEQ_LEN * dt_val
    print(
        f"[+] fs = {fs_val:.1f} Hz (dt = {dt_val:.6f} s) | SEQ_LEN = {SEQ_LEN} -> window = {win_sec:.4f} s | "
        f"cycles: {win_sec * 0.5:.3f} @ 0.5Hz, {win_sec * 1.0:.3f} @ 1.0Hz, {win_sec * 2.0:.3f} @ 2.0Hz"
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

    def make_fullseq_windows(inp_list, targ_list):
        xs, ys = [], []
        for inp, targ in zip(inp_list, targ_list):
            xn = (inp - mean_x) / std_x
            yn = (targ - mean_y) / std_y
            n = len(xn)
            if n < SEQ_LEN:
                continue
            starts = np.arange(0, n - SEQ_LEN + 1, STRIDE)
            idx = starts[:, None] + np.arange(SEQ_LEN)
            xs.append(torch.from_numpy(xn[idx]))
            ys.append(torch.from_numpy(yn[idx]))
        if not xs:
            raise ValueError(f"No windows created: check SEQ_LEN={SEQ_LEN} against run lengths.")
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    X_tr, Y_tr = make_fullseq_windows(train_inps, train_targs)
    X_va, Y_va = make_fullseq_windows(val_inps, val_targs)
    train_loader = DataLoader(SubsequenceDataset(X_tr, Y_tr), batch_size=BATCH_SIZE, shuffle=True)

    model = SurgeThrustFullSeqLSTM().to(DEVICE)
    history = {"epoch": [], "train_loss": [], "val_loss": []}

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
        best_val = float("inf")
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
            va_preds = predict_chunked(model, X_va, chunk_size=EVAL_CHUNK_SIZE)
            va_loss = compute_seq_loss(criterion, va_preds, Y_va).item()
            scheduler.step(va_loss)

            history["epoch"].append(ep)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)

            if va_loss < best_val and SAVE_MODELS:
                best_val = va_loss
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), MODEL_CHECKPOINT)

            if ep == 1 or ep % 10 == 0 or ep == EPOCHS:
                print(f"  Epoch [{ep:3d}/{EPOCHS}] | Train MSE: {tr_loss:.6f} | Val MSE: {va_loss:.6f}")

        if SAVE_MODELS:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(history, HISTORY_CHECKPOINT)

    rollout_step = max(1, STRIDE)

    # 1. Verify fit on training run(s)
    train_nrmse_list = []
    first_tr_true, first_tr_pred = None, None
    for c in train_cases:
        _, dt_tr, tr_inp, tr_targ = load_and_preprocess_surge_fx(c["path"], apply_filter=True)
        res = rollout_full_sequence_run_with_warmup(
            model,
            (tr_inp - mean_x) / std_x,
            (tr_targ - mean_y) / std_y,
            dt=dt_tr,
            rollout_stride=rollout_step,
            warmup_skip=ROLLOUT_WARMUP_SKIP,
            prefix_warmup_sec=ROLLOUT_PREFIX_WARMUP_SEC,
        )
        if res is not None:
            t_f, p_f, n_err = res
            train_nrmse_list.append((c["name"], n_err))
            if first_tr_true is None:
                first_tr_true, first_tr_pred = t_f, p_f

    for name, n_err in train_nrmse_list:
        print(f"[Train Rollout] {name:28s} | Fx NRMSE: {n_err * 100:.2f}%")

    # 2. Evaluate rollout on test/sanity run
    _, dt_te, te_inp, te_targ = load_and_preprocess_surge_fx(test_case["path"], apply_filter=True)
    te_inp_scaled = (te_inp - mean_x) / std_x
    te_true, te_pred, te_nrmse = rollout_full_sequence_run_with_warmup(
        model,
        te_inp_scaled,
        (te_targ - mean_y) / std_y,
        dt=dt_te,
        rollout_stride=rollout_step,
        warmup_skip=ROLLOUT_WARMUP_SKIP,
        prefix_warmup_sec=ROLLOUT_PREFIX_WARMUP_SEC,
    )
    print(f"[Test Rollout]  {test_case['name']:28s} | Fx NRMSE: {te_nrmse * 100:.2f}%")

    param_str = f"ep{len(history.get('epoch', [])) or EPOCHS}_stride{STRIDE}_seq{SEQ_LEN}"
    figs_to_show = []

    if PLOT_CONVERGENCE:
        fig_loss = plot_convergence_profile(history, OUTPUT_DIR, param_str, save_plots=SAVE_PLOTS)
        if fig_loss is not None:
            figs_to_show.append(fig_loss)

    if PLOT_ROLLOUT:
        fig_r, (ax_tr, ax_te) = plt.subplots(2, 1, figsize=(9.5, 5.8), sharex=False)
        n_show_tr = min(len(first_tr_true), max(1, int(round(PLOT_DURATION_SEC / dt_val))))
        n_show_te = min(len(te_true), max(1, int(round(PLOT_DURATION_SEC / dt_te))))
        t_axis_tr = np.arange(n_show_tr) * dt_val
        t_axis_te = np.arange(n_show_te) * dt_te

        ax_tr.plot(
            t_axis_tr, first_tr_true[:n_show_tr], color="black", alpha=0.65,
            label=f"Train True ({train_cases[0]['name']})"
        )
        ax_tr.plot(
            t_axis_tr, first_tr_pred[:n_show_tr], color="blue",
            label=f"Train Pred (NRMSE={train_nrmse_list[0][1] * 100:.1f}%)"
        )
        ax_tr.set_ylabel("$\\Delta F_x$ [N]")
        ax_tr.set_title("Training Run Full-Seq Rollout Check")
        ax_tr.grid(True)
        ax_tr.legend(loc="upper right")

        ax_te.plot(
            t_axis_te, te_true[:n_show_te], color="black", alpha=0.65,
            label=f"Test True ({test_case['name']})"
        )
        ax_te.plot(
            t_axis_te, te_pred[:n_show_te], color="red",
            label=f"Test Pred (NRMSE={te_nrmse * 100:.1f}%)"
        )
        ax_te.set_xlabel("Relative Time [s]")
        ax_te.set_ylabel("$\\Delta F_x$ [N]")
        ax_te.set_title(f"Rollout ({test_case['name']})")
        ax_te.grid(True)
        ax_te.legend(loc="upper right")

        if SAVE_PLOTS:
            out_r = OUTPUT_DIR / f"rollout_surge_fx_fullseq_{test_case['name']}_{param_str}.pdf"
            fig_r.savefig(out_r, format="pdf", bbox_inches="tight")
            print(f"[+] Rollout plot saved to: {out_r.resolve()}")
        figs_to_show.append(fig_r)

    if PLOT_INPUT_CHECK:
        t_diag, _, raw_diag_inp, _ = load_and_preprocess_surge_fx(
            test_case["path"], apply_filter=False, decimate_to_target=ENABLE_DECIMATE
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
            test_case["path"], apply_filter=False, decimate_to_target=False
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