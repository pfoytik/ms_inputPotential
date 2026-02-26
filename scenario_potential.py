"""
scenario_potential.py

Computes Scenario Potential (SP) for evacuation scenarios across Ladris (Evac-1)
and Fleet simulation datasets.

Scenario Potential quantifies how much of a scenario's road degradation is
concentrated on high-capacity (high-potential) segments. High SP means the
blocked roads are the ones a modeler would expect to drive poor outcomes
(major highways, multi-lane arterials). Low SP means critical outcomes are
being driven by roads that wouldn't normally be expected to matter — the
"surprising" scenarios this paper targets.

Formula (general, continuous degradation):
    P(i)  = lanes_i * speed_i          [capacity proxy for segment i]
    d(i)  = (default_i - actual_i) / default_i  in [0, 1]
    SP(x) = sum_i[ P(i) * d(i) ] / sum_all[ P(i) ]

For binary blocking (current data):
    d(i) = 1 if segment i is blocked, 0 otherwise
    SP(x) = sum_{blocked} P(i) / sum_{all} P(i)

SP is in [0, 1] and is comparable across simulators and network sizes.
"""

import json
import pickle
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Network loading
# ---------------------------------------------------------------------------

LADRIS_SEGMENT_KEY = "AC91D0B60F78BEFB85DE39CD9C3D2623"


def load_ladris_network(network_path):
    """Load Ladris road network and compute per-segment potential.

    Args:
        network_path (str | Path): Path to the Ladris JSON network file.

    Returns:
        segment_potential (dict): {segment_id (int): potential (float)}
        total_potential (float): Sum of potential across all segments.
    """
    with open(network_path) as f:
        network = json.load(f)

    segment_potential = {}
    for seg in network:
        seg_id = seg[LADRIS_SEGMENT_KEY]
        potential = seg["num_lanes"] * seg["speed_mph"]
        segment_potential[seg_id] = potential

    total_potential = sum(segment_potential.values())
    return segment_potential, total_potential


def load_fleet_network(segments_path):
    """Load Fleet road network from XML and compute per-segment potential.

    Uses Freeflow_Speed (the speed vehicles travel under uncongested conditions)
    rather than Speed_Limit, consistent with the conference paper implementation.

    Args:
        segments_path (str | Path): Path to Fleet segments.xml.

    Returns:
        segment_potential (dict): {segment_id (str): potential (float)}
        total_potential (float): Sum of potential across all segments.
    """
    tree = ET.parse(segments_path)
    root = tree.getroot()

    segment_potential = {}
    for seg in root.findall("Segment"):
        seg_id = seg.find("ID").text
        lanes = int(seg.find("Number_of_Lanes").text)
        speed = int(seg.find("Freeflow_Speed").text)
        segment_potential[seg_id] = lanes * speed

    total_potential = sum(segment_potential.values())
    return segment_potential, total_potential


# ---------------------------------------------------------------------------
# Scenario loading
# ---------------------------------------------------------------------------

def load_scenarios_from_db(db_path, output_in_seconds=False, drop_zero_t90=False):
    """Load all scenarios from a SQLite database.

    Args:
        db_path (str | Path): Path to the .db file.
        output_in_seconds (bool): If True, converts output_90 from seconds to
            hours (Fleet stores time in seconds; Ladris stores in hours).
        drop_zero_t90 (bool): If True, drops rows where output_90 == 0.
            Use for Ladris datasets where T90=0 indicates a silent simulation
            failure (API error / dropped connection), not a real outcome.
            These rows have the same n_blocked distribution as successful runs,
            confirming they are not "total network failure" scenarios.
            Fleet timeout scenarios (T90 = 6.5h) are kept as critical by design.

    Returns:
        list[dict]: Each dict has keys:
            'id'              - scenario primary key
            'output_90_hours' - evacuation clearance time for 90th pct vehicle (hours)
            'output_100_hours'- evacuation clearance time for 100th pct vehicle (hours)
            'blocked_ids'     - list of blocked segment IDs (int for Ladris, str for Fleet)
    """
    conn = sqlite3.connect(db_path)
    query = "SELECT id, input, output_90, output_100 FROM scenarios"
    if drop_zero_t90:
        query += " WHERE output_90 > 0"
    rows = conn.execute(query).fetchall()
    conn.close()

    scenarios = []
    for row in rows:
        blocked_ids = pickle.loads(row[1])
        out_90 = row[2]
        out_100 = row[3]

        if output_in_seconds:
            out_90 = out_90 / 3600.0 if out_90 is not None else None
            out_100 = out_100 / 3600.0 if out_100 is not None else None

        scenarios.append({
            "id": row[0],
            "output_90_hours": out_90,
            "output_100_hours": out_100,
            "blocked_ids": blocked_ids,
        })

    return scenarios


# ---------------------------------------------------------------------------
# Scenario Potential computation
# ---------------------------------------------------------------------------

def compute_sp(blocked_ids, segment_potential, total_potential):
    """Compute Scenario Potential for a single scenario (binary blocking).

    SP(x) = sum_{blocked} P(i) / sum_{all} P(i)

    Args:
        blocked_ids (list): IDs of blocked segments.
        segment_potential (dict): {seg_id: potential} for the full network.
        total_potential (float): sum of all segment potentials (denominator).

    Returns:
        sp (float): Scenario Potential in [0, 1].
        blocked_potential (float): Raw numerator (sum of blocked segment potentials).
        n_recognized (int): Number of blocked IDs found in the network dict.
            IDs not found contribute 0 potential (logged for diagnostics).
    """
    blocked_potential = 0.0
    n_recognized = 0

    for seg_id in blocked_ids:
        p = segment_potential.get(seg_id, 0.0)
        blocked_potential += p
        if p > 0.0:
            n_recognized += 1

    sp = blocked_potential / total_potential if total_potential > 0.0 else 0.0
    return sp, blocked_potential, n_recognized


def compute_sp_continuous(segment_speeds, default_speeds, segment_potential, total_potential):
    """Compute Scenario Potential for continuous speed degradations (future use).

    SP(x) = sum_i[ P(i) * d(i) ] / sum_all[ P(i) ]
    where d(i) = (default_i - actual_i) / default_i in [0, 1]

    Args:
        segment_speeds (dict): {seg_id: actual_speed} for all degraded segments.
        default_speeds (dict): {seg_id: default_speed} for the full network.
        segment_potential (dict): {seg_id: potential} for the full network.
        total_potential (float): sum of all segment potentials (denominator).

    Returns:
        sp (float): Scenario Potential in [0, 1].
    """
    weighted_degradation = 0.0
    for seg_id, actual_speed in segment_speeds.items():
        default = default_speeds.get(seg_id, 0.0)
        if default == 0.0:
            continue
        d = max(0.0, (default - actual_speed) / default)
        weighted_degradation += segment_potential.get(seg_id, 0.0) * d

    return weighted_degradation / total_potential if total_potential > 0.0 else 0.0


# ---------------------------------------------------------------------------
# DataFrame builder
# ---------------------------------------------------------------------------

def build_scenario_df(scenarios, segment_potential, total_potential):
    """Compute SP for all scenarios and return as a DataFrame.

    Args:
        scenarios (list[dict]): Output of load_scenarios_from_db().
        segment_potential (dict): Per-segment potential from load_*_network().
        total_potential (float): Total network potential (denominator).

    Returns:
        pd.DataFrame with columns:
            id                  - scenario primary key
            output_90_hours     - T90 evacuation time in hours
            output_100_hours    - T100 evacuation time in hours
            n_blocked           - number of segments blocked in the scenario
            n_recognized        - number of blocked IDs found in the network
            blocked_potential   - raw sum of potential for blocked segments
            scenario_potential  - SP in [0, 1]
    """
    records = []
    for s in scenarios:
        sp, bp, n_rec = compute_sp(
            s["blocked_ids"], segment_potential, total_potential
        )
        records.append({
            "id": s["id"],
            "output_90_hours": s["output_90_hours"],
            "output_100_hours": s["output_100_hours"],
            "n_blocked": len(s["blocked_ids"]),
            "n_recognized": n_rec,
            "blocked_potential": bp,
            "scenario_potential": sp,
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main: build and save datasets
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"


def main():
    import argparse
    from datasets import add_datasets_arg, parse_datasets_arg, get_dataset_config

    parser = argparse.ArgumentParser(
        description="Compute Scenario Potential (SP) for one or more datasets."
    )
    add_datasets_arg(parser)
    args = parser.parse_args()
    dataset_keys = parse_datasets_arg(args.datasets)

    output_dir = DATA_DIR / "scenario_potential"
    output_dir.mkdir(exist_ok=True)

    # Cache loaded networks by sim_type to avoid reloading for each dataset
    networks = {}

    for key in dataset_keys:
        cfg = get_dataset_config(key)

        if not cfg["db"].exists():
            print(f"Skipping {key}: DB not found ({cfg['db']})")
            continue

        # Load network once per sim_type
        sim_type = cfg["sim_type"]
        if sim_type not in networks:
            if sim_type == "ladris":
                print(f"Loading Ladris network...")
                seg_pot, total_pot = load_ladris_network(cfg["network_path"])
            else:
                print(f"Loading Fleet network...")
                seg_pot, total_pot = load_fleet_network(cfg["segments_path"])
            print(f"  Segments: {len(seg_pot):,}, Total potential: {total_pot:.1f}")
            networks[sim_type] = (seg_pot, total_pot)

        seg_pot, total_pot = networks[sim_type]

        print(f"Processing {key} ({cfg['label']})...")
        scenarios = load_scenarios_from_db(
            cfg["db"], cfg["output_in_seconds"], cfg["drop_zero_t90"]
        )
        df = build_scenario_df(scenarios, seg_pot, total_pot)

        out_path = output_dir / f"{key}_sp.csv"
        df.to_csv(out_path, index=False)
        print(f"  Scenarios: {len(df):,}, SP range: "
              f"[{df['scenario_potential'].min():.4f}, "
              f"{df['scenario_potential'].max():.4f}], Saved: {out_path.name}")

    print("\nDone.")


if __name__ == "__main__":
    main()
