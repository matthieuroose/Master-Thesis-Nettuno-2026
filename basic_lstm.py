"""
NETTUNO Experiment 1: Square-One Surge LSTM (Full-Sequence Target, 1 Output: Fx / C_T)
FLOW Research Group - VUB / ULB (BRUFACE)

Baseline pipeline on pure surge runs using full-sequence targets:
- Inputs: [xi(t), epsilon(t)] only (no My-derived azimuth features)
- Target: Full-sequence C_T(t) of shape (N_sub, SEQ_LEN, 1) from zero-mean Fx fluctuations
- Supports 1-run sanity check (train & rollout on the same run) or multi-run train/test split
- Reports physical window duration (SEQ_LEN * dt) and cycle counts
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
SEQ_TRAN_SKIP = 10        # Initial steps inside each window skipped in loss (0 = all steps)
ROLLOUT_WARMUP_SKIP = 10  # Initial steps inside each window skipped during rollout averaging
SPLIT_RATIO = 0.80
TEST_SELECTION = "middle"  # "middle" or "last" (used when SINGLE_RUN_SANITY_CHECK = False)

# Rollout plot time span [s]
PLOT_DURATION_SEC = 5.0

# Full-sequence 1-output LSTM architecture: (B, SEQ_LEN, 2) -> (B, SEQ_LEN, 1)
INPUT_DIM = 2
OUTPUT_DIM = 1
NUM_LAYERS = 1
HIDDEN_DIM = 64
DENSE1_DIM = 32
DROPOUT = 0.0

# Training & VRAM-safe evaluation hyperparameters
EPOCHS = 120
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


def load_and_preprocess_surge_fx(file_path: Path, apply_filter: bool = True):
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
    if ENABLE_DECIMATE and TARGET_FS is not None and fs > TARGET_FS * 1.05:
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
# 3. MAIN PIPELINE (1-RUN SANITY CHECK OR TRAIN/VAL/TEST SPLIT)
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
        _, _, tr_inp, tr_targ = load_and_preprocess_surge_fx(c["path"], apply_filter=True)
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
            train_nrmse_list.append((c["name"], n_err))
            if first_tr_true is None:
                first_tr_true, first_tr_pred = t_f, p_f

    for name, n_err in train_nrmse_list:
        print(f"[Train Rollout] {name:28s} | Fx NRMSE: {n_err * 100:.2f}%")

    # 2. Evaluate rollout on test/sanity run
    _, dt_te, te_inp, te_targ = load_and_preprocess_surge_fx(test_case["path"], apply_filter=True)
    te_true, te_pred, te_nrmse = rollout_full_sequence_run(
        model,
        (te_inp - mean_x) / std_x,
        (te_targ - mean_y) / std_y,
        mean_y,
        std_y,
        rollout_stride=rollout_step,
        warmup_skip=ROLLOUT_WARMUP_SKIP,
    )
    print(f"[Test Rollout]  {test_case['name']:28s} | Fx NRMSE: {te_nrmse * 100:.2f}%")

    # Loss plot
    fig_loss, ax_l = plt.subplots(figsize=(7.5, 4.2))
    ax_l.plot(history["epoch"], history["train_loss"], label="Train MSE (Full-Seq)")
    ax_l.plot(history["epoch"], history["val_loss"], label="Val MSE (Full-Seq)")
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("MSE (Normalized $\\Delta C_T$)")
    ax_l.set_title(f"Surge $F_x$ Full-Seq Convergence (SEQ_LEN={SEQ_LEN}, {win_sec:.3f}s @ {fs_val:.0f}Hz)")
    ax_l.grid(True)
    ax_l.legend()
    if SAVE_PLOTS:
        fig_loss.savefig(OUTPUT_DIR / "convergence_surge_fx_fullseq.pdf", format="pdf", bbox_inches="tight")

    # Rollout plot over PLOT_DURATION_SEC
    fig_r, (ax_tr, ax_te) = plt.subplots(2, 1, figsize=(9.0, 5.5), sharex=False)
    n_show_tr = min(len(first_tr_true), max(1, int(round(PLOT_DURATION_SEC / dt_val))))
    n_show_te = min(len(te_true), max(1, int(round(PLOT_DURATION_SEC / dt_te))))
    t_axis_tr = np.arange(n_show_tr) * dt_val
    t_axis_te = np.arange(n_show_te) * dt_te

    ax_tr.plot(t_axis_tr, first_tr_true[:n_show_tr], color="black", alpha=0.65,
               label=f"Train True ({train_cases[0]['name']})")
    ax_tr.plot(t_axis_tr, first_tr_pred[:n_show_tr], color="blue",
               label=f"Train Pred (NRMSE={train_nrmse_list[0][1] * 100:.1f}%)")
    ax_tr.set_ylabel("$\\Delta F_x$ [N]")
    ax_tr.set_title("Training Run Full-Seq Rollout Check")
    ax_tr.grid(True)
    ax_tr.legend(loc="upper right")

    ax_te.plot(t_axis_te, te_true[:n_show_te], color="black", alpha=0.65, label=f"Test True ({test_case['name']})")
    ax_te.plot(t_axis_te, te_pred[:n_show_te], color="red", label=f"Test Pred (NRMSE={te_nrmse * 100:.1f}%)")
    ax_te.set_xlabel("Relative Time [s]")
    ax_te.set_ylabel("$\\Delta F_x$ [N]")
    ax_te.set_title(f"Rollout ({test_case['name']})")
    ax_te.grid(True)
    ax_te.legend(loc="upper right")

    if SAVE_PLOTS:
        fig_r.savefig(
            OUTPUT_DIR / f"rollout_surge_fx_fullseq_{test_case['name']}_seq{SEQ_LEN}.pdf",
            format="pdf",
            bbox_inches="tight",
        )

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig_loss)
        plt.close(fig_r)


if __name__ == "__main__":
    main()