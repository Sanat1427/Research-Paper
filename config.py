"""
Hyperparameter and path configuration for ASH-HI RUL reproduction.

Reference: Kim & Park (2025), Sensors 25(12):3662
https://www.mdpi.com/1424-8220/25/12/3662
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_ROOT / "models"
FIGURE_DIR = OUTPUT_ROOT / "figures"
LOG_DIR = OUTPUT_ROOT / "logs"

for _p in (DATA_ROOT, MODEL_DIR, FIGURE_DIR, LOG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset sampling frequencies (Table 1, paper Section 2.1)
# ---------------------------------------------------------------------------
NASA_IMS_FS = 20_000  # 20 kHz (Table 1)
PHM2012_FS = 25_600   # 25.6 kHz

# Samples per vibration record/file
NASA_IMS_RECORD_SAMPLES = 20_480
PHM2012_RECORD_SAMPLES = 256_000  # ~10 s at 25.6 kHz (typical PHM layout)

# ---------------------------------------------------------------------------
# Algorithm thresholds (Section 3.2–3.3)
# ---------------------------------------------------------------------------
CE_THRESHOLD = 1e-6          # Algorithm 1: average PSD cross-entropy stop
SKEWNESS_DELTA_THRESHOLD = 1e-3  # Algorithm 2: smoothing convergence (paper Section 3.3)
FPT_SIGMA_MULTIPLIER = 3.0   # Section 4.1: μ + 3σ on first 200 ASH-HI points
FPT_BASELINE_POINTS = 200    # Section 4.1

# ---------------------------------------------------------------------------
# Model hyperparameters (Section 4.2)
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH = 200
INPUT_FEATURES = 3           # current, z-score, min-max ASH-HI
SYSTEM_HI_LENGTH = 200
SYSTEM_HI_FEATURES = 2       # initial + FPT ASH-HI curves

LSTM_HIDDEN = 64
TRANSFORMER_D_MODEL = 64
TRANSFORMER_NHEAD = 4
TRANSFORMER_ENCODER_LAYERS = 2
TRANSFORMER_DECODER_LAYERS = 2
TRANSFORMER_DIM_FEEDFORWARD = 128
DROPOUT = 0.1

# Training (Section 4.2)
PRETRAIN_EPOCHS = 100
TRANSFER_EPOCHS = 50
LEARNING_RATE = 0.001
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-5

# ---------------------------------------------------------------------------
# Cross-validation bearing identifiers used in paper (Section 5)
# ---------------------------------------------------------------------------
PHM2012_BEARINGS = [
    "PHM_1-1", "PHM_1-2", "PHM_2-1", "PHM_2-2", "PHM_3-1", "PHM_3-2"
]
NASA_IMS_BEARINGS = ["IMS_1-1", "IMS_1-2", "IMS_2-1"]

# Paper Table 5 target MSE (proposed model)
PAPER_MSE = {
    "PHM_1-1": 0.0091,
    "PHM_1-2": 0.0085,
    "PHM_2-1": 0.0097,
    "PHM_2-2": 0.0082,
    "PHM_3-1": 0.0040,
    "PHM_3-2": 0.0067,
    "IMS_1-1": 0.0011,
    "IMS_1-2": 0.0012,
    "IMS_2-1": 0.0023,
}

RANDOM_SEED = 42
