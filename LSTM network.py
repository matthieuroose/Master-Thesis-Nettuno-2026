# %% [0] USER CONTROL DASHBOARD: ALL PARAMETERS, FLAGS & HYPERPARAMETERS
# ==============================================================================
# Modify all settings here without needing to scroll through the script logic.
# ==============================================================================
from pathlib import Path

# --- DIRECTORIES ---
DATA_DIR = Path(
    r"C:\Users\matth\OneDrive - Vrije Universiteit Brussel\Electromechanical Engineering"
    r"\Master's Thesis - Data-Driven Modelling Nettuno\Experiments\Experiment 1"
    #r"\surge\surge_data"
    r"\pitch\pitch_data"
)

# --- REPRODUCIBILITY & HARDWARE ---
SEED = 42
DEVICE_OVERRIDE = None  # None for auto-detect (CUDA if available else CPU), or "cpu", "cuda"

# --- EXECUTION & CACHING FLAGS ---
FORCE_RETRAIN = False    # True: Trains from scratch; False: Loads cached MODEL_CHECKPOINT
SAVE_MODELS = True         # True: Saves best weights & training history to disk
SAVE_PLOTS = True       # True: Exports vector PDF figures to OUTPUT_DIR
SHOW_PLOTS = True       # True: Opens interactive matplotlib visual windows (plt.show)

# --- DATASET SCREENING / EPSILON FILTERING ---
INCLUDE_ALL_RUNS = False  # True: keeps all pure runs; False: enforces MIN_EPSILON / MAX_EPSILON bounds
MIN_EPSILON = None        # Lower bound on epsilon = V_hub / U_inf (None = no min, 1e-4 = drop A=0, 0.05 = 5% lock-in)
MAX_EPSILON = 0.35        # Upper bound on epsilon = V_hub / U_inf (e.g., 0.35 drops outliers like A1d505 at 242.5%; None = no max)

# --- PREPROCESSING & FILTERING CONFIGURATION ---
# FILTER_TYPE Options: "butterworth" or "savgol"
FILTER_TYPE = "savgol"

# Butterworth filter parameters (Zero-phase filtfilt)
FILTER_CUTOFF = 20.0    # [Hz] Low-pass cutoff; preserves 1P (4Hz), 2P (8Hz), 3P (12Hz)
FILTER_ORDER = 2        # Effective 4th order in bidirectional filtfilt

# Savitzky-Golay filter parameters
SG_POLYORDER = 3        # Local polynomial degree (window dynamically scaled to ~20 Hz)

# --- ROTOR HARMONIC CLOCK INPUT (Virtual Azimuth Encoder via My) ---
INCLUDE_ROTOR_SINE = True
AZIMUTH_BAND_HZ = (3.6, 4.2)  # Tight passband around measured 1P (~3.91 Hz), rejects f_ex & 0.5 Hz sidebands
ROTOR_FREQ_HZ = 3.915         # Nominal label for output folder naming

# --- MODEL ARCHITECTURE ---
NUM_LAYERS = 2                # 2 layers to capture both wake induction lag and 1P-3P harmonics
INPUT_DIM = 4 if INCLUDE_ROTOR_SINE else 2  # [xi(t), epsilon(t), sin(psi(t)), cos(psi(t))]
HIDDEN_DIM = 128        # LSTM hidden state dimension
DENSE1_DIM = 64         # First dense projection layer dimension
DENSE2_DIM = 32         # Second dense projection layer dimension
OUTPUT_DIM = 2          # [C_T(t), C_Q(t)]
DROPOUT = 0.05

# --- DATA PARTITIONING & SEQUENCING (METHOD 1) ---
SPLIT_RATIO = 0.80      # First 80% of each training case to Train; final 20% to Validation
TEST_SELECTION = "middle"  # "middle" (interpolation test) or "last" (boundary/extrapolation)
SEQ_LEN = 200           # Sliding window length [samples] (200 samples = 5.0 s at 40 Hz)
STRIDE = 1              # Step size for sequence generation (1 = maximal overlap)

# --- OPTIMIZATION & TRAINING HYPERPARAMETERS ---
EPOCHS = 300            # Run for longer (stop safely anytime via 'stop' + Enter or Ctrl+C)
BATCH_SIZE = 256        # Training batch size for DataLoader
LEARNING_RATE = 1e-3    # Initial Adam learning rate
LR_FACTOR = 0.8         # ReduceLROnPlateau decay multiplier
LR_PATIENCE = 8         # Epochs without validation improvement before LR decay
MIN_LR = 1e-6           # Lower bound for learning rate
GRAD_CLIP = 1.0         # Gradient norm clipping threshold
EVAL_CHUNK_SIZE = 2048  # Chunk size for non-training evaluations (prevents VRAM OOM)

# --- TURBINE CONSTANTS (1:75 Scale DTU 10MW) ---
D_ROTOR = 2.381
R_ROTOR = D_ROTOR / 2.0
H_HUB = 2.190
U_INF = 3.90
RHO_AIR = 1.225
A_ROTOR = 3.141592653589793 * (R_ROTOR ** 2)

Q_DYN_THRUST = 0.5 * RHO_AIR * A_ROTOR * (U_INF ** 2)           # ~41.45 N
Q_DYN_TORQUE = 0.5 * RHO_AIR * A_ROTOR * R_ROTOR * (U_INF ** 2)  # ~49.34 N*m

# --- VISUALIZATION TUNING (CELL [3]) ---
TIME_ZOOM_WINDOW = (0.0, 10.0)  # Time axis range in seconds (None for full duration)
DIAG_ZOOM_WINDOW = (10.0, 20.0) # Input channel diagnostic time window
FIG_SIZE_ROLLOUT = (9.5, 5.8)
FIG_SIZE_CONV = (8.0, 5.2)
FIG_SIZE_DIAG = (10.5, 5.2)
LINEWIDTH_MEAS = 1.0
LINEWIDTH_SIM = 1.0
COLOR_MEAS = "black"
COLOR_FX_SIM = "b"
COLOR_MX_SIM = "r"
ALPHA_MEAS = 0.60
GRID_ALPHA = 0.40

# --- OUTPUT DIRECTORIES & NAMING ---
_sine_tag = f"_1psine{ROTOR_FREQ_HZ:g}hz" if INCLUDE_ROTOR_SINE else "_nosine"
if INCLUDE_ALL_RUNS:
    _eps_tag = "_allruns"
else:
    _min_str = f"min{MIN_EPSILON:g}" if MIN_EPSILON is not None else "nomin"
    _max_str = f"max{MAX_EPSILON:g}" if MAX_EPSILON is not None else "nomax"
    _eps_tag = f"_eps_{_min_str}_{_max_str}"

OUTPUT_DIR = DATA_DIR.parent / f"pitch_lstm_method1_{NUM_LAYERS}L{FILTER_TYPE.lower()}{_sine_tag}{_eps_tag}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CHECKPOINT = OUTPUT_DIR / "best_turbine_lstm.pt"
HISTORY_CHECKPOINT = OUTPUT_DIR / "training_history.pt"
PLOT_DATA_CACHE = OUTPUT_DIR / "simulation_plot_data.pt"


# %% [1] IMPORTS, SEEDING & ARCHITECTURAL DEFINITIONS
# ==============================================================================
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import re
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter, filtfilt, savgol_filter, hilbert

# Windows non-blocking console input
try:
    import msvcrt
    HAS_MSVCRT = True
except ImportError:
    HAS_MSVCRT = False

def set_global_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_global_seed(SEED)

if DEVICE_OVERRIDE is not None:
    DEVICE = torch.device(DEVICE_OVERRIDE)
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print(f"[+] Active PyTorch Target Device: {DEVICE}")
print(f"    - LSTM Layers:        {NUM_LAYERS} | Input Dim: {INPUT_DIM} (Rotor Sine: {INCLUDE_ROTOR_SINE}, f_1P={ROTOR_FREQ_HZ} Hz)")
if DEVICE.type == "cuda":
    gpu_id = torch.cuda.current_device()
    print(f"    - GPU Name:           {torch.cuda.get_device_name(gpu_id)}")
    print(f"    - Dedicated VRAM:     {torch.cuda.get_device_properties(gpu_id).total_memory / (1024**3):.2f} GB")
print("=" * 65)

def filter_signal_zero_phase(sig: np.ndarray, fs: float, cutoff: float = FILTER_CUTOFF, order: int = FILTER_ORDER) -> np.ndarray:
    nyq = 0.5 * fs
    normal_cutoff = min(cutoff / nyq, 0.99)
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    dc_offset = np.mean(sig)
    return filtfilt(b, a, sig - dc_offset) + dc_offset

def extract_virtual_azimuth(my_raw: np.ndarray, fs: float,
                            band_hz: tuple = AZIMUTH_BAND_HZ) -> np.ndarray:
    """Extracts instantaneous rotor azimuth psi(t) from My via zero-phase bandpass + Hilbert."""
    nyq = 0.5 * fs
    b, a = butter(3, [band_hz[0] / nyq, band_hz[1] / nyq], btype="band")
    my_1p = filtfilt(b, a, my_raw.astype(np.float64) - np.mean(my_raw))
    return np.angle(hilbert(my_1p)).astype(np.float32)

def parse_case(file_path: Path) -> dict:
    stem = file_path.stem
    freq_match = re.search(r"F(\d+d\d+)", stem)
    amp_match = re.search(r"A(\d+d\d+)", stem)
    php_match = re.search(r"php([+-]?\d+)", stem)
    motion = stem.split("_")[0]
    freq = float(freq_match.group(1).replace("d", ".")) if freq_match else None
    amp = float(amp_match.group(1).replace("d", ".")) if amp_match else None

    # Nominal kinematic velocity ratio epsilon = V_hub / U_inf
    if freq is not None and amp is not None:
        if motion == "surge":
            v_hub = 2.0 * np.pi * freq * amp
        elif motion == "pitch":
            v_hub = 2.0 * np.pi * freq * np.deg2rad(amp) * H_HUB
        else:
            v_hub = 0.0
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

def load_and_preprocess_file(file_path: Path, apply_filter: bool = True, include_rotor_sine: bool = INCLUDE_ROTOR_SINE):
    col_names = ["time", "displacement", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    df = pd.read_csv(file_path, names=col_names, header=None)

    time_arr = df["time"].to_numpy(dtype=np.float32)
    dt = float(np.median(np.diff(time_arr)))
    fs = 1.0 / dt
    raw_disp = df["displacement"].to_numpy(dtype=np.float32)
    is_pitch = "pitch" in file_path.stem.lower()

    if apply_filter:
        if FILTER_TYPE.lower() == "butterworth":
            disp_filtered = filter_signal_zero_phase(raw_disp, fs, cutoff=FILTER_CUTOFF, order=FILTER_ORDER)
            disp_vel = np.gradient(disp_filtered, dt)
        elif FILTER_TYPE.lower() == "savgol":
            calc_win = int(np.round(((SG_POLYORDER + 1) * fs) / (2.0 * np.pi * FILTER_CUTOFF)))
            win_len = calc_win if calc_win % 2 != 0 else calc_win + 1
            win_len = max(win_len, 7)
            disp_filtered = savgol_filter(raw_disp, window_length=win_len, polyorder=SG_POLYORDER, deriv=0)
            disp_vel = savgol_filter(raw_disp, window_length=win_len, polyorder=SG_POLYORDER, deriv=1, delta=dt)
        else:
            raise ValueError(f"Unknown FILTER_TYPE: '{FILTER_TYPE}'. Use 'butterworth' or 'savgol'.")
    else:
        disp_filtered = raw_disp
        disp_vel = np.gradient(raw_disp, dt)

    if is_pitch:
        theta_rad = np.deg2rad(disp_filtered)
        theta_vel_rad = np.deg2rad(disp_vel) if (apply_filter and FILTER_TYPE == "savgol") else (disp_vel * (np.pi / 180.0))
        xi = (theta_rad * H_HUB) / D_ROTOR
        v_hub = theta_vel_rad * H_HUB
        epsilon = v_hub / U_INF
    else:
        xi = disp_filtered / D_ROTOR
        v_hub = disp_vel
        epsilon = v_hub / U_INF

    if include_rotor_sine:
        my_raw = df["My"].to_numpy(dtype=np.float32)
        psi = extract_virtual_azimuth(my_raw, fs, band_hz=AZIMUTH_BAND_HZ)
        sin_1p = np.sin(psi).astype(np.float32)
        cos_1p = np.cos(psi).astype(np.float32)
        inputs = np.column_stack([xi.astype(np.float32), epsilon.astype(np.float32), sin_1p, cos_1p])
    else:
        inputs = np.column_stack([xi.astype(np.float32), epsilon.astype(np.float32)])

    fx = df["Fx"].to_numpy(dtype=np.float32)
    mx = df["Mx"].to_numpy(dtype=np.float32)

    if apply_filter:
        if FILTER_TYPE.lower() == "butterworth":
            fx = filter_signal_zero_phase(fx, fs, cutoff=FILTER_CUTOFF, order=FILTER_ORDER)
            mx = filter_signal_zero_phase(mx, fs, cutoff=FILTER_CUTOFF, order=FILTER_ORDER)
        elif FILTER_TYPE.lower() == "savgol":
            fx = savgol_filter(fx, window_length=win_len, polyorder=SG_POLYORDER, deriv=0)
            mx = savgol_filter(mx, window_length=win_len, polyorder=SG_POLYORDER, deriv=0)

    # Zero-mean fluctuations to eliminate session-to-session load-cell tare offsets
    fx = fx - np.mean(fx)
    mx = mx - np.mean(mx)

    C_T = fx / Q_DYN_THRUST
    C_Q = mx / Q_DYN_TORQUE
    targets = np.column_stack([C_T.astype(np.float32), C_Q.astype(np.float32)])

    return time_arr, inputs, targets

class SubsequenceDataset(Dataset):
    def __init__(self, X: torch.Tensor, Y: torch.Tensor):
        self.X = X
        self.Y = Y

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

class ScaledTurbineLSTM(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                 dense1_dim=DENSE1_DIM, dense2_dim=DENSE2_DIM, output_dim=OUTPUT_DIM, dropout=DROPOUT):
        super(ScaledTurbineLSTM, self).__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc1 = nn.Linear(hidden_dim, dense1_dim)
        self.act1 = nn.Tanh()
        self.fc2 = nn.Linear(dense1_dim, dense2_dim)
        self.act2 = nn.Tanh()
        self.fc_out = nn.Linear(dense2_dim, output_dim)
        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
                hidden_size = self.lstm.hidden_size
                param.data[hidden_size:2 * hidden_size].fill_(1.0)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, x, states=None):
        out, states = self.lstm(x, states)
        last_step = out[:, -1, :]
        feat1 = self.act1(self.fc1(last_step))
        feat2 = self.act2(self.fc2(feat1))
        y_pred = self.fc_out(feat2)
        return y_pred, states

def predict_chunked(model, X_cpu, chunk_size=EVAL_CHUNK_SIZE):
    model.eval()
    N = X_cpu.size(0)
    preds_list = []
    with torch.no_grad():
        for i in range(0, N, chunk_size):
            bx = X_cpu[i:i + chunk_size].to(DEVICE, non_blocking=True)
            batch_preds, _ = model(bx)
            preds_list.append(batch_preds.cpu())
    return torch.cat(preds_list, dim=0)


# %% [2] COMPUTATIONAL PIPELINE: METHOD 1 (TIME-DOMAIN SPLIT & FAST EXECUTION)
# ==============================================================================
all_files = sorted(list(DATA_DIR.glob("*.csv")))
if not all_files:
    raise FileNotFoundError(f"No CSV files found in '{DATA_DIR}'. Check your path.")

print("=" * 65)
print(f"[+] Dataset Screening (INCLUDE_ALL_RUNS = {INCLUDE_ALL_RUNS}"
      + (")" if INCLUDE_ALL_RUNS else f" | MIN_EPS={MIN_EPSILON}, MAX_EPS={MAX_EPSILON})"))
print("-" * 65)

pure_cases = []
for p in all_files:
    meta = parse_case(p)
    if meta["motion"] not in ["surge", "pitch"] or meta["php"] is not None:
        continue

    eps = meta["epsilon"]
    eps_pct = f"{eps * 100:6.2f}%" if eps is not None else "   N/A "

    if INCLUDE_ALL_RUNS:
        keep = True
        reason = "KEPT (all runs)"
    else:
        if eps is None:
            keep = False
            reason = "DROPPED (missing f/A metadata)"
        elif MIN_EPSILON is not None and eps < MIN_EPSILON:
            keep = False
            reason = f"DROPPED (eps < {MIN_EPSILON*100:g}%)"
        elif MAX_EPSILON is not None and eps > MAX_EPSILON:
            keep = False
            reason = f"DROPPED (eps > {MAX_EPSILON*100:g}%)"
        else:
            keep = True
            reason = "KEPT"

    print(f"  {meta['name']:28s} | eps = {eps_pct} | {reason}")
    if keep:
        pure_cases.append(meta)

print("=" * 65)

if len(pure_cases) < 2:
    raise ValueError("Need at least 2 retained runs for distinct train/test splits.")

# Test split based on TEST_SELECTION
if TEST_SELECTION == "middle":
    test_idx = len(pure_cases) // 2
    test_case = pure_cases.pop(test_idx)
    train_cases = pure_cases
elif TEST_SELECTION == "last":
    train_cases = pure_cases[:-1]
    test_case = pure_cases[-1]
else:
    raise ValueError(f"Unknown TEST_SELECTION: '{TEST_SELECTION}'. Use 'middle' or 'last'.")

print(f"--> Active Filtering Mode: {FILTER_TYPE.upper()} (Cutoff: {FILTER_CUTOFF} Hz)")
print(f"--> Number of Training Runs: {len(train_cases)}")
print(f"--> Held-out ({TEST_SELECTION.capitalize()}) Test Run: {test_case['name']}")

all_train_inputs, all_train_targets = [], []
all_val_inputs, all_val_targets = [], []

for c in train_cases:
    _, inp, targ = load_and_preprocess_file(c["path"], apply_filter=True, include_rotor_sine=INCLUDE_ROTOR_SINE)
    n_points = len(inp)
    split_idx = int(n_points * SPLIT_RATIO)

    all_train_inputs.append(inp[:split_idx])
    all_train_targets.append(targ[:split_idx])

    all_val_inputs.append(inp[split_idx:])
    all_val_targets.append(targ[split_idx:])

train_inputs_concat = np.vstack(all_train_inputs)
train_targets_concat = np.vstack(all_train_targets)

# Channel-wise normalization computed strictly on the training partition
mean_X = np.mean(train_inputs_concat, axis=0)
std_X  = np.std(train_inputs_concat, axis=0) + 1e-8
print(f"[+] Input mean_X: {np.round(mean_X, 5)} | std_X: {np.round(std_X, 5)}")

mean_Y = np.mean(train_targets_concat, axis=0)
std_Y  = np.std(train_targets_concat, axis=0) + 1e-8
print(f"[+] Input mean_Y: {np.round(mean_Y, 5)} | std_Y: {np.round(std_Y, 5)}")

def standardize_input(x: np.ndarray) -> np.ndarray:
    return (x - mean_X) / std_X

def standardize_target(y: np.ndarray) -> np.ndarray:
    return (y - mean_Y) / std_Y

def inverse_target(y_norm: np.ndarray) -> np.ndarray:
    return y_norm * std_Y + mean_Y

def build_subsequences(inp_list, targ_list):
    b_inps, b_targs = [], []
    for inp, targ in zip(inp_list, targ_list):
        inp_norm = standardize_input(inp)
        targ_norm = standardize_target(targ)
        N = len(inp_norm)
        if N < SEQ_LEN:
            continue
        starts = np.arange(0, N - SEQ_LEN + 1, STRIDE)
        idx_matrix = starts[:, None] + np.arange(SEQ_LEN)
        b_inps.append(torch.from_numpy(inp_norm[idx_matrix]))
        b_targs.append(torch.from_numpy(targ_norm[starts + SEQ_LEN - 1]))
    return torch.cat(b_inps, dim=0), torch.cat(b_targs, dim=0)

# Build training dataset & loader
X_train_cpu, Y_train_cpu = build_subsequences(all_train_inputs, all_train_targets)
train_dataset = SubsequenceDataset(X_train_cpu.pin_memory(), Y_train_cpu.pin_memory())
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

# Build validation tensor
X_val_cpu, Y_val_cpu = build_subsequences(all_val_inputs, all_val_targets)
X_val_cpu = X_val_cpu.pin_memory()

print(f"\n[+] Training Subsequences (First {int(SPLIT_RATIO*100)}% of runs, stride={STRIDE}): {len(train_dataset)}")
print(f"[+] Validation Subsequences (Final {int((1-SPLIT_RATIO)*100)}% of runs, stride={STRIDE}): {X_val_cpu.size(0)}")

model = ScaledTurbineLSTM(
    input_dim=INPUT_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dense1_dim=DENSE1_DIM,
    dense2_dim=DENSE2_DIM,
    output_dim=OUTPUT_DIM,
    dropout=DROPOUT
).to(DEVICE)

history = None
completed_epochs = EPOCHS

# Safe checkpoint retrieval
if MODEL_CHECKPOINT.exists() and not FORCE_RETRAIN:
    try:
        print(f"\n[+] Loading checkpoint from {MODEL_CHECKPOINT.resolve()}...")
        model.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=DEVICE))
        model.eval()
        if HISTORY_CHECKPOINT.exists():
            history = torch.load(HISTORY_CHECKPOINT)
            if history and "epoch" in history and len(history["epoch"]) > 0:
                completed_epochs = history["epoch"][-1]
    except Exception as err:
        print(f"[!] Checkpoint incompatible ({err}). Retraining...")
        FORCE_RETRAIN = True

if FORCE_RETRAIN:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
    )
    scaler = torch.amp.GradScaler("cuda") if DEVICE.type == "cuda" else None

    history = {"epoch": [], "train_loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")
    completed_epochs = 0
    stop_requested = False
    console_input_buf = ""

    print(f"\n[+] Starting LSTM Training (Layers: {NUM_LAYERS}, Epochs: {EPOCHS}, Stride: {STRIDE}, Batch Size: {BATCH_SIZE})...")
    print(f"[*] (Type 'stop' + Enter in console or press Ctrl+C to stop safely and keep model weights)\n")

    try:
        for ep in range(1, EPOCHS + 1):
            model.train()
            running_train_loss = 0.0

            for bx, by in train_loader:
                bx = bx.to(DEVICE, non_blocking=True)
                by = by.to(DEVICE, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                if DEVICE.type == "cuda":
                    with torch.amp.autocast("cuda"):
                        preds, _ = model(bx)
                        loss = criterion(preds, by)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    preds, _ = model(bx)
                    loss = criterion(preds, by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                    optimizer.step()

                running_train_loss += loss.item() * bx.size(0)

            epoch_train_loss = running_train_loss / len(train_dataset)

            val_preds_cpu = predict_chunked(model, X_val_cpu, chunk_size=EVAL_CHUNK_SIZE)
            epoch_val_loss = criterion(val_preds_cpu, Y_val_cpu).item()

            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(epoch_val_loss)

            history["epoch"].append(ep)
            history["train_loss"].append(epoch_train_loss)
            history["val_loss"].append(epoch_val_loss)
            history["lr"].append(current_lr)
            completed_epochs = ep

            if ep % 5 == 0 or ep == 1:
                print(f"  Epoch [{ep:3d}/{EPOCHS}] - Train MSE: {epoch_train_loss:.6f} | Val MSE: {epoch_val_loss:.6f} | LR: {current_lr:.1e}")

            if epoch_val_loss < best_val_loss and SAVE_MODELS:
                best_val_loss = epoch_val_loss
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), MODEL_CHECKPOINT)

            if HAS_MSVCRT:
                while msvcrt.kbhit():
                    ch = msvcrt.getwche()
                    if ch in ("\r", "\n"):
                        cmd = console_input_buf.strip().lower()
                        console_input_buf = ""
                        if cmd == "stop":
                            print(f"\n[!] 'stop' command registered! Stopping training at epoch {ep}...")
                            stop_requested = True
                            break
                    elif ch == "\b":
                        console_input_buf = console_input_buf[:-1]
                    else:
                        console_input_buf += ch

            if stop_requested:
                print(f"[+] Early termination via console at epoch {completed_epochs}.")
                break

    except KeyboardInterrupt:
        print(f"\n[!] KeyboardInterrupt detected at epoch {completed_epochs}.")

    if SAVE_MODELS:
        if not MODEL_CHECKPOINT.exists():
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_CHECKPOINT)
        model.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=DEVICE))
        torch.save(history, HISTORY_CHECKPOINT)
        print(f"[+] Model checkpoint & history preserved up to epoch {completed_epochs} in: {OUTPUT_DIR}")

# --- Test Rollout: Evaluated on the Chosen Test Run ---
model.eval()
print(f"\nRunning dynamic simulation rollout on test run: {test_case['name']}...")
t_test, test_inp, test_targ = load_and_preprocess_file(test_case["path"], apply_filter=True, include_rotor_sine=INCLUDE_ROTOR_SINE)
test_inp_scaled = standardize_input(test_inp)

T = len(test_inp_scaled)
n_windows = T - SEQ_LEN + 1
starts = np.arange(n_windows)
idx_matrix = starts[:, None] + np.arange(SEQ_LEN)

X_test_cpu = torch.from_numpy(test_inp_scaled[idx_matrix])
test_preds = predict_chunked(model, X_test_cpu, chunk_size=EVAL_CHUNK_SIZE)

preds_scaled = np.zeros((T, 2), dtype=np.float32)
preds_scaled[SEQ_LEN - 1 :] = test_preds.numpy()
preds = inverse_target(preds_scaled)

eval_slice = slice(SEQ_LEN, len(t_test))
true_fx = test_targ[eval_slice, 0] * Q_DYN_THRUST
pred_fx = preds[eval_slice, 0] * Q_DYN_THRUST
true_mx = test_targ[eval_slice, 1] * Q_DYN_TORQUE
pred_mx = preds[eval_slice, 1] * Q_DYN_TORQUE

nrmse_fx = np.sqrt(np.mean((true_fx - pred_fx) ** 2)) / (np.max(true_fx) - np.min(true_fx))
nrmse_mx = np.sqrt(np.mean((true_mx - pred_mx) ** 2)) / (np.max(true_mx) - np.min(true_mx))

print(f"\nSimulation Performance on Held-out Test Run:")
print(f"  Fx Windowed NRMSE: {nrmse_fx * 100:.2f}%")
print(f"  Mx Windowed NRMSE: {nrmse_mx * 100:.2f}%")

t_diag, raw_diag_inp, _ = load_and_preprocess_file(test_case["path"], apply_filter=False, include_rotor_sine=INCLUDE_ROTOR_SINE)
scaled_diag_inp = standardize_input(test_inp)

plot_data = {
    "t_test_rel": t_test[eval_slice] - t_test[eval_slice][0],
    "true_fx": true_fx,
    "pred_fx": pred_fx,
    "true_mx": true_mx,
    "pred_mx": pred_mx,
    "nrmse_fx": nrmse_fx,
    "nrmse_mx": nrmse_mx,
    "case_name": test_case["name"],
    "history": history,
    "epochs": completed_epochs if history else EPOCHS,
    "stride": STRIDE,
    "seq_len": SEQ_LEN,
    "num_layers": NUM_LAYERS,
    "include_rotor_sine": INCLUDE_ROTOR_SINE,
    "rotor_freq_hz": ROTOR_FREQ_HZ,
    "t_diag_rel": t_diag - t_diag[0],
    "raw_diag_inp": raw_diag_inp,
    "scaled_diag_inp": scaled_diag_inp,
    "filter_cutoff": FILTER_CUTOFF,
    "filter_type": FILTER_TYPE,
    "test_selection": TEST_SELECTION
}

if SAVE_MODELS:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(plot_data, PLOT_DATA_CACHE)
    print(f"[+] All results saved to {PLOT_DATA_CACHE.name}. Ready for Cell [3].")


# %% [3] MODULAR VISUAL TUNING (RUN REPEATEDLY WITHOUT RETRAINING)
# ==============================================================================
if "plot_data" not in globals():
    if PLOT_DATA_CACHE.exists():
        plot_data = torch.load(PLOT_DATA_CACHE)
        print(f"[+] Loaded simulation data from cache: {PLOT_DATA_CACHE.name}")
    else:
        raise FileNotFoundError("Run Cell [2] first.")

filter_tag = plot_data.get("filter_type", FILTER_TYPE).capitalize()
test_mode_str = plot_data.get("test_selection", TEST_SELECTION).capitalize()
layers_used = plot_data.get("num_layers", NUM_LAYERS)

# --- PLOT 1: DYNAMIC SIMULATION ROLLOUT ---
fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_ROLLOUT, sharex=True)

# Thrust (Fx)
axes[0].plot(
    plot_data["t_test_rel"], plot_data["true_fx"],
    color=COLOR_MEAS, alpha=ALPHA_MEAS, linewidth=LINEWIDTH_MEAS,
    label=rf"Measured $F_x$ ({filter_tag} {plot_data['filter_cutoff']:g} Hz)"
)
axes[0].plot(
    plot_data["t_test_rel"], plot_data["pred_fx"],
    color=COLOR_FX_SIM, linewidth=LINEWIDTH_SIM,
    label=rf"LSTM ({layers_used}L) Rollout $F_x$ (NRMSE: {plot_data['nrmse_fx'] * 100:.1f}%)"
)
axes[0].set_ylabel(r"Thrust Fluctuation $F_x$ [N]", fontsize=10)
axes[0].grid(True, alpha=GRID_ALPHA)
axes[0].legend(loc="upper right", framealpha=0.9, fontsize=8.5)
axes[0].set_title(f"Dynamic Simulation Rollout: {plot_data['case_name']} ({test_mode_str} Test, {layers_used}L, {filter_tag})", fontsize=11, weight="bold")

# Moment (Mx)
axes[1].plot(
    plot_data["t_test_rel"], plot_data["true_mx"],
    color=COLOR_MEAS, alpha=ALPHA_MEAS, linewidth=LINEWIDTH_MEAS,
    label=rf"Measured $M_x$ ({filter_tag} {plot_data['filter_cutoff']:g} Hz)"
)
axes[1].plot(
    plot_data["t_test_rel"], plot_data["pred_mx"],
    color=COLOR_MX_SIM, linewidth=LINEWIDTH_SIM,
    label=rf"LSTM ({layers_used}L) Rollout $M_x$ (NRMSE: {plot_data['nrmse_mx'] * 100:.1f}%)"
)
axes[1].set_ylabel(r"Shaft Moment Fluctuation $M_x$ [Nm]", fontsize=10)
axes[1].set_xlabel("Relative Time [s]", fontsize=10)
axes[1].grid(True, alpha=GRID_ALPHA)
axes[1].legend(loc="upper right", framealpha=0.9, fontsize=8.5)

if TIME_ZOOM_WINDOW is not None:
    axes[1].set_xlim(TIME_ZOOM_WINDOW)

plt.tight_layout()
if SAVE_PLOTS:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_rollout_out = OUTPUT_DIR / f"rollout_{plot_data['case_name']}_{layers_used}L_{filter_tag.lower()}.pdf"
    fig.savefig(pdf_rollout_out, format="pdf", bbox_inches="tight")
    print(f"[+] Rollout plot saved to: {pdf_rollout_out.resolve()}")

if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)

# --- PLOT 2: CONVERGENCE PROFILE (TRAIN VS VALIDATION) ---
if plot_data["history"] is not None and len(plot_data["history"].get("epoch", [])) > 0:
    hist = plot_data["history"]
    fig_conv, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=FIG_SIZE_CONV, sharex=True, gridspec_kw={"height_ratios": [2.5, 1]})

    ax_loss.plot(hist["epoch"], hist["train_loss"], marker="o", markersize=3, color="#0055d4", lw=1.5, label="Train Loss (MSE)")
    ax_loss.plot(hist["epoch"], hist["val_loss"], marker="s", markersize=3, color="#e65100", lw=1.5, label="Val Loss (MSE)")
    ax_loss.set_ylabel("Loss (MSE, Dimensionless)", fontsize=10)
    ax_loss.set_title(f"Error Convergence — {layers_used}-Layer LSTM ({filter_tag} Filtered)", fontsize=11, weight="bold")
    ax_loss.grid(True, linestyle=":", alpha=0.5)
    ax_loss.legend(loc="upper right", fontsize=9)

    ax_lr.plot(hist["epoch"], hist["lr"], color="black", lw=1.2, label="Learning Rate")
    ax_lr.set_xlabel("Epoch", fontsize=10)
    ax_lr.set_ylabel("Learning Rate", fontsize=9)
    ax_lr.set_yscale("log")
    ax_lr.grid(True, linestyle=":", alpha=0.5)
    ax_lr.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    if SAVE_PLOTS:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        conv_fig_path = OUTPUT_DIR / f"error_convergence_{layers_used}L_{filter_tag.lower()}.pdf"
        fig_conv.savefig(conv_fig_path, format="pdf", bbox_inches="tight")
        print(f"[+] Convergence plot saved to: {conv_fig_path.resolve()}")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig_conv)

# --- PLOT 3: INPUT DIAGNOSTIC CHECK ---
t_diag_ref = plot_data["t_diag_rel"]
if DIAG_ZOOM_WINDOW is not None:
    diag_zoom = (t_diag_ref >= DIAG_ZOOM_WINDOW[0]) & (t_diag_ref <= DIAG_ZOOM_WINDOW[1])
else:
    diag_zoom = np.ones_like(t_diag_ref, dtype=bool)

fig_diag, axes_diag = plt.subplots(2, 2, figsize=FIG_SIZE_DIAG, sharex=True)

fig_diag.suptitle(f"Input Kinematics: {filter_tag} Filter Verification", fontsize=11, weight="bold", y=0.98)

axes_diag[0, 0].plot(plot_data["t_diag_rel"][diag_zoom], plot_data["raw_diag_inp"][diag_zoom, 0], color="navy", lw=1.2)
axes_diag[0, 0].set_ylabel(r"Raw $\xi(t)$ [-]", fontsize=9)
axes_diag[0, 0].set_title("Unfiltered Displacement", fontsize=10, weight="bold")
axes_diag[0, 0].grid(True, linestyle=":", alpha=0.5)

axes_diag[0, 1].plot(plot_data["t_diag_rel"][diag_zoom], plot_data["scaled_diag_inp"][diag_zoom, 0], color="royalblue", lw=1.2)
axes_diag[0, 1].set_ylabel(r"Scaled $\tilde{\xi}(t)$ [-]", fontsize=9)
axes_diag[0, 1].set_title(rf"{filter_tag} Filtered & Scaled $\xi(t)$", fontsize=10, weight="bold")
axes_diag[0, 1].grid(True, linestyle=":", alpha=0.5)

axes_diag[1, 0].plot(plot_data["t_diag_rel"][diag_zoom], plot_data["raw_diag_inp"][diag_zoom, 1], color="darkred", lw=1.2)
axes_diag[1, 0].set_ylabel(r"Raw $\epsilon(t)$ (np.gradient) [-]", fontsize=9)
axes_diag[1, 0].set_xlabel("Relative Time [s]", fontsize=9)
axes_diag[1, 0].grid(True, linestyle=":", alpha=0.5)

axes_diag[1, 1].plot(plot_data["t_diag_rel"][diag_zoom], plot_data["scaled_diag_inp"][diag_zoom, 1], color="crimson", lw=1.2)
axes_diag[1, 1].set_ylabel(rf"Scaled $\tilde{{\epsilon}}(t)$ ({filter_tag} Gradient) [-]", fontsize=9)
axes_diag[1, 1].set_xlabel("Relative Time [s]", fontsize=9)
axes_diag[1, 1].grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
if SAVE_PLOTS:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    input_check_path = OUTPUT_DIR / f"input_channels_{layers_used}L_{filter_tag.lower()}_check.pdf"
    fig_diag.savefig(input_check_path, format="pdf", bbox_inches="tight")
    print(f"[+] Input diagnostic plot saved to: {input_check_path.resolve()}")

if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig_diag)