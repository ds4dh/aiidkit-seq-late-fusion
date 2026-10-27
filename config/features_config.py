"""Registry of feature sets by version.

v3.7 is used by the main models.
v3.8 is used by the pathogen-specific models.
"""

from config.features_v37 import V37_FEATURES
from config.features_v38 import V38_FEATURES

FEATURES_CONFIG = {
    'v3.7': V37_FEATURES,
    'v3.8': V38_FEATURES,
}