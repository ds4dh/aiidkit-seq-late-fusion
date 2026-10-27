"""Add the pathogen-group labels and history predictors to the raw train, validation and test files.

For every group, label_infection_grp_<group>_0030d is
    1     if a species of the group had a clinically significant infection in the next 30 days,
    -100  if the window is censored, or (MASK_UNKNOWN_SPECIES) a bacterial infection without an
          identified species and without a group member occurred,
    0     otherwise.
InfGrp_<group>_Last30d is the label of the previous window (an infection with the group in the last 30 days); 0 at t = 0.

Species are the STCS strings of species_next_30d, e.g. '|B:E. coli|V:CMV|'.
The models use the first four groups; the other bacterial groups are counted for the description of the remaining infections.

Usage: python add_group_labels.py
"""

import os
import re
import pandas as pd

# Settings
DATA_DIR = "local/v3.8/time_step_030d"
SPLITS = ["train", "validation", "test"]
OUT_SUFFIX = "_grp"  # train.parquet -> train_grp.parquet
SPECIES_COL = "species_next_30d"
PATIENT_COL = "patientid"
LABEL_FMT = "label_infection_grp_{}_0030d"
FEAT_FMT = "InfGrp_{}_Last30d"  # infection with the group in the last 30 days
CENSORED = "CENSORED"
MISSING_LABEL = -100
MASK_UNKNOWN_SPECIES = True  # infection without identified species -> -100 instead of 0

# Pathogen groups
GROUPS = {
    "enterobacterales":      ["B:E. coli", "B:Klebsiella sp", "B:Enterobacter", "B:Other enterobacteria"],
    "gn_nonfermenters":      ["B:Pseudomonas aeruginosa", "B:Acinetobacter", "B:Stenotrophomonas",
                              "B:Burkholderia cenocepacia"],
    "gram_positive":         ["B:Enterococcus", "B:Staph aureus", "B:MSSA", "B:MRSA", "B:St. coagulase negative",
                              "B:Streptococcus sp", "B:Pneumococcus", "B:Other GP bacteria"],
    "clostridium":           ["B:Clostridium sp"],
    "other_gn_bacteria":     ["B:Other non-enteric GN bacteria"],
    "anaerobic_bacteria":    ["B:Other anaerobic bacteria", "B:Bacteroides fragilis"],
    "other_opportunistic":   ["B:Nocardia", "B:Legionella", "B:MOTT", "B:M. tuberculosis group"],
    "other_bacteria":        ["B:Haemophilus influenzae", "B:Actinomyces", "B:Other bacteria"],
}

# Infections without an identified species
UNKNOWN_SPECIES = ["B:Missing", "V:Missing", "F:Missing", "F:Fungus unidentified", "F:Bioassay pos"]


# Labels and predictors
def parse(value) -> set:
    """Return the set of species in a species string, e.g. '|B:E. coli|V:CMV|' -> {'B:E. coli', 'V:CMV'}."""
    if not isinstance(value, str) or value == "":
        return set()
    return {re.sub(r"\s+", " ", t) for t in value.strip("|").split("|") if t}


def add_group_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add the label of every group."""
    tokens = df[SPECIES_COL].apply(parse)
    censored = tokens.apply(lambda t: CENSORED in t)

    for gid, members in GROUPS.items():
        members = set(members)
        category = next(iter(members))[0]  # 'B' (bacteria)
        unknown = {u for u in UNKNOWN_SPECIES if u[0] == category} if MASK_UNKNOWN_SPECIES else set()

        positive = tokens.apply(lambda t: bool(t & members))
        masked = tokens.apply(lambda t: bool(t & unknown)) | censored

        y = pd.Series(0, index=df.index, dtype="int64")
        y[masked] = MISSING_LABEL
        y[positive] = 1  # a known group member is positive
        df[LABEL_FMT.format(gid)] = y
    return df


def add_group_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add InfGrp_<group>_Last30d: 1 if a group member occurred in the previous window, 0 at t = 0."""
    df = df.sort_values(["patientkey", "time_step"]).reset_index(drop=True)
    steps = df.groupby("patientkey")["time_step"].diff().dropna()
    assert (steps == 1).all(), "time steps must be consecutive within a patient"

    prev_tokens = df.groupby("patientkey")[SPECIES_COL].shift(1).apply(parse)  # no previous window at t = 0

    new = {}
    for gid, members in GROUPS.items():
        members = set(members)
        new[FEAT_FMT.format(gid)] = prev_tokens.apply(lambda t: bool(t & members)).astype("int8")
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def unmapped_tokens(df: pd.DataFrame) -> set:
    """Return the species of the file that are in no group; they count as 0 for every group."""
    seen = set().union(*df[SPECIES_COL].apply(parse))
    known = {m for members in GROUPS.values() for m in members} | set(UNKNOWN_SPECIES) | {CENSORED}
    return seen - known


def statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return the positive and masked windows of every group."""
    rows = []
    for gid in GROUPS:
        y = df[LABEL_FMT.format(gid)]
        pos = y == 1
        rows.append(dict(group=gid,
                         pos_windows=int(pos.sum()),
                         pos_patients=int(df.loc[pos, PATIENT_COL].nunique()),
                         masked_windows=int((y == MISSING_LABEL).sum()),
                         pos_rate_pct=round(100 * pos.sum() / max((y != MISSING_LABEL).sum(), 1), 3)))
    return pd.DataFrame(rows)


def main():
    """Add labels and predictors to every split and save them as <split>_grp.parquet."""
    pd.set_option("display.width", 200)
    for split in SPLITS:
        path = os.path.join(DATA_DIR, f"{split}.parquet")
        df = pd.read_parquet(path)
        print(f"\n=== {split}: {len(df)} windows, {df[PATIENT_COL].nunique()} patients ===")

        extra = unmapped_tokens(df)
        if extra:
            print("not in any group (counted as 0):", sorted(extra))

        df = add_group_labels(df)
        df = add_group_features(df)
        print(statistics(df).to_string(index=False))

        out = os.path.join(DATA_DIR, f"{split}{OUT_SUFFIX}.parquet")
        df.to_parquet(out, index=False)
        print(f"saved {out}")


if __name__ == "__main__":
    main()