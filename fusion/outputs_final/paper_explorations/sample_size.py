"""Sample size check for the test set (Riley et al., 2021).

1. Events needed for a 95% CI of width 0.10 around a pre-specified C-statistic of 0.70 (Hanley and McNeil, 1982).
2. Design effect: observed patient-clustered CI width compared with the width under independence.
"""

import math

def auroc_se(A, n_pos, n_neg):
    """Hanley & McNeil (1982) standard error of the C-statistic."""
    Q1 = A / (2 - A)
    Q2 = 2 * A * A / (1 + A)
    return math.sqrt((A * (1 - A)
                      + (n_pos - 1) * (Q1 - A * A)
                      + (n_neg - 1) * (Q2 - A * A)) / (n_pos * n_neg))

Z = 1.959964
C_ANTICIPATED = 0.70  # pre-specified, not the observed value
TARGET_WIDTH  = 0.10
N_POS, N_NEG  = 812, 43977 - 812

# 1. Events required
Q2 = 2 * C_ANTICIPATED**2 / (1 + C_ANTICIPATED)
req = (Q2 - C_ANTICIPATED**2) / (TARGET_WIDTH / (2 * Z))**2

# 2. Design effect of patient clustering, from the observed test AUROC and CI
w_indep = 2 * Z * auroc_se(0.830, N_POS, N_NEG)
w_obs   = 0.847 - 0.812
deff    = (w_obs / w_indep) ** 2

print(f"events required : {req:.0f}")
print(f"events available: {N_POS}  ({N_POS/req:.1f}x)")
print(f"width if independent: {w_indep:.3f} | observed: {w_obs:.3f} | DEFF: {deff:.2f}")