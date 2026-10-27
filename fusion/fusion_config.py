"""Paths, seeds, hyperparameters and feature lists for the main models."""

from config.features_config import FEATURES_CONFIG
from models import SeqClassifier, LateLinear, LateGated

# Paths
BASE_PATH = 'local/v3.7/time_step_030d/processed_cleaned/'
TRAIN_CSV = BASE_PATH + 'train_cleaned.csv'
VAL_CSV   = BASE_PATH + 'validation_cleaned.csv'
TEST_CSV  = BASE_PATH + 'test_cleaned.csv'

# Column names
TARGET_COL = 'label_infection_bacteria_0030d'
PATIENT_KEY = 'patientkey'
TIME_STEP = 'time_step'

# Random seeds; one model is trained per seed.
SEEDS = [42, 123, 7, 2024, 99, 0, 1, 2, 3, 5]

# Hidden sizes compared during model selection
HIDDEN_SIZES = [32, 64, 128]

# Training
EPOCHS = 120
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING = 20
GRAD_CLIP = 1.0
SCHEDULER_PATIENCE = 6
SCHEDULER_FACTOR = 0.5
MIN_SPECIFICITY = 0.90
MIN_SENSITIVITY = 0.80
USE_CLASS_WEIGHTING = True
USE_CLASS_WEIGHTING_TREE = False

# Generative GRUs for the log error-ratio
GEN_HIDDEN = 64
GEN_EPOCHS = 600
GEN_LR = 1e-3
GEN_BATCH = 256
GEN_PATIENCE = 8

# Feature set
DATASET_VERSION = 'v3.7'
SELECTED_FEATURE_CONFIG = 'selected'

STATIC_CAT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['static_cat'])
STATIC_CONT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['static_cont'])
DYNAMIC_CONT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['dynamic_cont'])
DYNAMIC_BINARY = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['dynamic_binary'])

STATIC_FEATURES = STATIC_CAT + STATIC_CONT
DYNAMIC_FEATURES = DYNAMIC_CONT + DYNAMIC_BINARY

# Recurrent cells compared during model selection
ARCHS = ['gru', 'lstm', 'rnn']

# Recurrent models: (name, constructor, training function).
# D-seq is GRU-Dyn and Concat-seq is GRU-Naïve in the manuscript.
ARCH_REGISTRY = [
    ('D-seq', lambda arch, nd, ns, hs: SeqClassifier(arch, nd, hs, static_size=0), 'train_seq'),
    ('Concat-seq', lambda arch, nd, ns, hs: SeqClassifier(arch, nd, hs, static_size=ns), 'train_seq'),
    ('Late-Linear', lambda arch, nd, ns, hs: LateLinear(nd, ns, hs, arch=arch), 'train_model'),
    ('Late-Gated', lambda arch, nd, ns, hs: LateGated(nd, ns, hs, arch=arch), 'train_model'),
]

# Output directories
OUT_TREES = 'outputs_final/trees'
OUT_SEQ = 'outputs_final/seq'
OUT_SEQ_LLR = 'outputs_final/seq_llr'  # with the log error-ratio
OUT_GENERATIVE = 'outputs_final/generative'  # generative GRUs and log error-ratio features