"""
datasets.py

Central registry of all known simulation datasets.

Adding a new dataset:
  1. Drop the SQLite .db file into data/
  2. Add an entry to DATASET_REGISTRY with sim_type "ladris" or "fleet"
  3. Run: python scenario_potential.py --datasets <new_key>
          python analysis.py --datasets <new_key>
          python baselines.py --datasets <new_key>
          python potential_prim.py --datasets <new_key>

Simulator types:
  "ladris"  — Evac-1 (Ladris), T90 stored in hours, drop zero-T90 rows
  "fleet"   — Fleet, T90 stored in seconds, keep 6.5h timeouts

Output paths are derived from the dataset key:
  data/scenario_potential/{key}_sp.csv
  data/analysis/{key}_labeled.csv
"""

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
ANA_DIR  = DATA_DIR / "analysis"

# ---------------------------------------------------------------------------
# Simulator-type properties (shared across all datasets of that type)
# ---------------------------------------------------------------------------

SIMULATOR_TYPES = {
    "ladris": {
        "output_in_seconds": False,
        "drop_zero_t90":     True,
        "network_path":      DATA_DIR / "ladris" / "C27F9DE4CE6780696685FB4A4E31E242_orig",
    },
    "fleet": {
        "output_in_seconds": True,
        "drop_zero_t90":     False,
        "segments_path":     DATA_DIR / "fleet" / "segments.xml",
    },
}

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

DATASET_REGISTRY = {
    # --- Ladris (Evac-1) ---
    "ladris_full": {
        "sim_type": "ladris",
        "label":    "Ladris",
        "db":       DATA_DIR / "guid_blocked_ladris_scenarios.db",
    },
    "ladris_conv1": {
        "sim_type": "ladris",
        "label":    "Ladris Conv1",
        "db":       DATA_DIR / "ladris_scenarios_conv1.db",
    },
    "ladris_conv2": {
        "sim_type":           "ladris",
        "label":              "Ladris Conv2",
        "db":                 DATA_DIR / "ladris_scenarios_conv2.db",
        "threshold_quantile": 0.75,   # conv2 targets high-T90 scenarios; use top quartile
    },
    # --- Fleet ---
    "fleet_full": {
        "sim_type": "fleet",
        "label":    "Fleet",
        "db":       DATA_DIR / "fleet_roadBlocked_scenarios.db",
    },
    "fleet_conv1": {
        "sim_type": "fleet",
        "label":    "Fleet Conv1",
        "db":       DATA_DIR / "fleet_scenarios_conv1.db",
    },
    "fleet_conv2": {
        "sim_type":           "fleet",
        "label":              "Fleet Conv2",
        "db":                 DATA_DIR / "fleet_scenarios_conv2.db",
        "threshold_quantile": 0.75,   # conv2 targets high-T90 scenarios; use top quartile
    },
}

# Datasets used when no --datasets argument is given
DEFAULT_DATASETS = ["ladris_full", "fleet_full"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_dataset_config(key):
    """Return a merged config dict for the given dataset key.

    Combines the dataset-specific entry with its simulator-type properties
    and adds derived output paths.

    Args:
        key: A key from DATASET_REGISTRY (e.g. "ladris_full", "fleet_conv1").

    Returns:
        dict with all config fields needed by scenario_potential, analysis,
        baselines, and potential_prim.

    Raises:
        KeyError if key is not registered.
    """
    if key not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset key '{key}'. "
            f"Registered keys: {list(DATASET_REGISTRY.keys())}"
        )
    ds = DATASET_REGISTRY[key].copy()
    ds.update(SIMULATOR_TYPES[ds["sim_type"]])
    ds["sim_key"]     = key
    ds["sp_csv"]      = DATA_DIR / "scenario_potential" / f"{key}_sp.csv"
    ds["labeled_csv"] = ANA_DIR / f"{key}_labeled.csv"
    return ds


def parse_datasets_arg(arg_list):
    """Validate a list of dataset keys and return them, or DEFAULT_DATASETS.

    Args:
        arg_list: list from argparse (None if flag not given).

    Returns:
        List of validated dataset key strings.
    """
    if arg_list is None:
        return list(DEFAULT_DATASETS)
    unknown = [k for k in arg_list if k not in DATASET_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown dataset key(s): {unknown}. "
            f"Registered: {list(DATASET_REGISTRY.keys())}"
        )
    return arg_list


def add_datasets_arg(parser):
    """Add --datasets argument to an argparse.ArgumentParser."""
    parser.add_argument(
        "--datasets",
        nargs="+",
        metavar="KEY",
        default=None,
        help=(
            "Dataset keys to process (default: %(default)s). "
            f"Known keys: {list(DATASET_REGISTRY.keys())}"
        ),
    )
