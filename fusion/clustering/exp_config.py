"""Settings of the clustering analysis of the longitudinal-pathway embeddings (Figure 6).

The analysis uses one trained Late-Gated model (seed 42, hidden size 64).
A scaler is fitted on the training embeddings and used for all splits.
Each month is analysed separately; no trajectory across months is modelled.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# fusion/ and the repository root must be importable.
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..'))

# Model
MODEL_DIR  = os.path.join(HERE, '..', 'outputs_final', 'seq_gru', 'saved_models')
MODEL_PT   = os.path.join(MODEL_DIR, 'Late-Gated_h64_seed42.pt')
MODEL_JSON = os.path.join(MODEL_DIR, 'Late-Gated_h64_seed42.json')

# Predictions of the same model
PRED_DIR  = os.path.join(HERE, '..', 'outputs_final', 'seq_gru', 'predictions')
PRED_TEST = os.path.join(PRED_DIR, 'Late-Gated_h64_seed42.csv')
PRED_VAL  = os.path.join(PRED_DIR, 'Late-Gated_h64_seed42_val.csv')

PRED_DIR_TRAIN = os.path.join(HERE, '..', 'outputs_final', 'seq_gru', 'predictions_train')
PRED_TRAIN = os.path.join(PRED_DIR_TRAIN, 'Late-Gated_h64_seed42_train.csv')

# Patient metadata (create_metadata/create_patient_metadata.py)
METADATA_CSV = os.path.join(HERE, '..', 'create_metadata', 'patient_metadata.csv')

SEED = 42
HIDDEN_SIZE = 64

# Embedding dimensions; columns are named '<embedding>_<i>'
EMB_DIMS = {'dyn_head': 64}

# Months (time_step is the month index)
# month m covers days (30(m - 1), 30m]
ANCHOR_LABELS = {0:'M0', 1:'M1', 2:'M2', 3:'M3', 6:'M6', 9:'M9', 12:'M12', 24:'M24', 48:'M48'}

# Column names
PATIENT_KEY = 'patientkey'
TIME_STEP = 'time_step'

# Okabe-Ito colour-blind safe palette
OKABE_ITO = {
    'black': '#000000', 'orange': '#E69F00', 'sky_blue': '#56B4E9',
    'green': '#009E73', 'yellow': '#F0E442', 'blue': '#0072B2',
    'vermillion': '#D55E00', 'purple': '#CC79A7',
}

# Output folders
OUT_ROOT   = os.path.join(HERE, 'outputs')
OUT_HIDDEN = os.path.join(OUT_ROOT, 'hidden_states')
OUT_REF    = os.path.join(OUT_ROOT, 'reference')
OUT_TABLES = os.path.join(OUT_ROOT, 'tables')
OUT_FIG    = os.path.join(OUT_ROOT, 'figures')

for _d in (OUT_ROOT, OUT_HIDDEN, OUT_REF, OUT_TABLES, OUT_FIG):
    os.makedirs(_d, exist_ok=True)