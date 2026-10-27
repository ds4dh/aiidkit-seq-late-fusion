"""Paths, seeds, hyperparameters, targets and feature lists of the pathogen-specific models."""

from config.features_config import FEATURES_CONFIG
from models import LateGated

# Paths
BASE_PATH = 'local/v3.8/time_step_030d/processed_cleaned/'
TRAIN_CSV = BASE_PATH + 'train_cleaned.csv'
VAL_CSV   = BASE_PATH + 'validation_cleaned.csv'
TEST_CSV  = BASE_PATH + 'test_cleaned.csv'

# Column names and targets (one model per target)
TARGET_COL = 'label_infection_bacteria_0030d'
TARGETS = {
    'enterobacterales': 'label_infection_grp_enterobacterales_0030d',
    'gn_nonfermenters': 'label_infection_grp_gn_nonfermenters_0030d',
    'gram_positive':    'label_infection_grp_gram_positive_0030d',
    'clostridium':      'label_infection_grp_clostridium_0030d',
}
PATIENT_KEY = 'patientkey'
TIME_STEP = 'time_step'

# Random seeds; one model is trained per seed.
SEEDS = [42, 123, 7, 2024, 99, 0, 1, 2, 3, 5]

# Hidden size
HIDDEN_SIZES = [64]

# Training
EPOCHS = 120
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING = 20
GRAD_CLIP = 1.0
SCHEDULER_PATIENCE = 6
SCHEDULER_FACTOR = 0.5
USE_CLASS_WEIGHTING = True

# Feature set
DATASET_VERSION = 'v3.8'
SELECTED_FEATURE_CONFIG = 'selected'

STATIC_CAT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['static_cat'])
STATIC_CONT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['static_cont'])
DYNAMIC_CONT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['dynamic_cont'])
DYNAMIC_BINARY = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['dynamic_binary'])

STATIC_FEATURES = STATIC_CAT + STATIC_CONT
DYNAMIC_FEATURES = DYNAMIC_CONT + DYNAMIC_BINARY

# Recurrent cell and model
ARCHS = ['gru']

ARCH_REGISTRY = [
    ('Late-Gated', lambda arch, nd, ns, hs: LateGated(nd, ns, hs, arch=arch), 'train_model'),
]

# Output directory
OUT_SEQ = 'outputs_pathogens/seq'