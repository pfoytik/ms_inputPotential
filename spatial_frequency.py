"""
spatial_frequency.py

Segment frequency analysis for discovered scenarios.

For each dataset, counts how often each road segment appears across the set of
scenarios discovered by Z-PRIM and standard PRIM. This surfaces which road names
drive each discovery method's results and whether both simulators agree spatially.

Cross-tool validation logic
----------------------------
The conference paper finding is that Z-PRIM (potential-aware discovery) from
BOTH Fleet and Evac-1 independently highlights the same geographic area
(east side — Dog Bar / Lower Colfax corridor) as the surprising-but-critical
region, while standard PRIM from both tools focuses on western high-capacity
routes. This script operationalizes that comparison.

Heatmap comparison
------------------
The 4-method KDE heatmap ({key}_method_heatmaps.png) shows whether Z-PRIM
discovers a spatially distinct cluster not highlighted by PRIM, CART, or RF.
Each panel is a Gaussian KDE over segment centroids weighted by discovery
frequency, drawn on a common geographic extent with the full network in gray.

Outputs
-------
  data/spatial/{key}_zprim_segment_freq.csv   — per-segment frequencies (Z-PRIM)
  data/spatial/{key}_prim_segment_freq.csv    — per-segment frequencies (std PRIM)
  data/spatial/{key}_cart_segment_freq.csv    — per-segment frequencies (CART)
  data/spatial/{key}_rf_segment_freq.csv      — per-segment frequencies (RF)
  data/spatial/road_name_mapping_ladris.csv   — full segment → road name lookup
  data/spatial/road_name_mapping_fleet.csv    — full segment → road name lookup
  data/spatial/{key}_top_segments.png         — bar chart: Z-PRIM vs PRIM top roads
  data/spatial/{key}_spatial_scatter.png      — map scatter: Z-PRIM vs PRIM locations
  data/spatial/{key}_method_heatmaps.png      — 2×2 KDE heatmap: all 4 methods
  data/spatial/cross_tool_top_roads.csv       — roads in top-N for BOTH simulators
  data/spatial/cross_tool_comparison.png      — side-by-side top roads across tools

Usage
-----
  python spatial_frequency.py
  python spatial_frequency.py --datasets ladris_conv1 fleet_conv1
  python spatial_frequency.py --datasets ladris_conv1 ladris_conv2 fleet_conv1 fleet_conv2
  python spatial_frequency.py --top_n 20
"""

import argparse
import json
import pickle
import sqlite3
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LADRIS_SEGMENT_KEY = "AC91D0B60F78BEFB85DE39CD9C3D2623"

BASE_DIR      = Path(__file__).parent
DATA_DIR      = BASE_DIR / "data"
SPATIAL_DIR   = DATA_DIR / "spatial"
PPRIM_DIR     = DATA_DIR / "potential_prim"
BASELINES_DIR = DATA_DIR / "baselines"

# Default to all four conv datasets for this script
DEFAULT_SPATIAL_DATASETS = [
    "ladris_conv1", "ladris_conv2", "fleet_conv1", "fleet_conv2"
]


# ---------------------------------------------------------------------------
# Network loading: names, coordinates, potential
# ---------------------------------------------------------------------------

def load_ladris_network_full(network_path: Path):
    """Load Ladris network with names, centroids, and potential per segment.

    Returns
    -------
    dict: {segment_id (int): {"name", "lat", "lon", "potential", "road_type"}}
    """
    with open(network_path) as f:
        data = json.load(f)

    segs = {}
    for seg in data:
        sid  = seg[LADRIS_SEGMENT_KEY]
        geom = seg.get("geometry", [])
        if geom:
            lons = [pt[0] for pt in geom]
            lats = [pt[1] for pt in geom]
            lat  = float(np.mean(lats))
            lon  = float(np.mean(lons))
        else:
            lat = lon = None

        segs[sid] = {
            "name":      seg.get("name", "Unknown"),
            "lat":       lat,
            "lon":       lon,
            "potential": seg.get("num_lanes", 1) * seg.get("speed_mph", 0),
            "road_type": seg.get("road_type", "unknown"),
        }
    return segs


def load_fleet_network_full(segments_path: Path):
    """Load Fleet network with names, centroids, and potential per segment.

    Builds the mapping as:
      segments.xml  →  segment_id → Link_ID, lanes, freeflow_speed
      links.xml     →  Link_ID   → road name, ANode, BNode
      nodes.xml     →  Node_ID   → lat, lon

    Returns
    -------
    dict: {segment_id (str): {"name", "lat", "lon", "potential"}}
    """
    links_path = segments_path.parent / "links.xml"
    nodes_path = segments_path.parent / "nodes.xml"

    # segments.xml: segment_id → link_id, lanes, speed
    seg_link  = {}
    seg_lanes = {}
    seg_speed = {}
    for seg in ET.parse(segments_path).getroot().findall("Segment"):
        sid = seg.find("ID").text
        seg_link[sid]  = seg.find("Link_ID").text
        seg_lanes[sid] = int(seg.find("Number_of_Lanes").text)
        seg_speed[sid] = int(seg.find("Freeflow_Speed").text)

    # links.xml: link_id → name, ANode, BNode
    link_name  = {}
    link_anode = {}
    link_bnode = {}
    for link in ET.parse(links_path).getroot():
        lid = link.find("ID").text
        name_el = link.find("Name")
        link_name[lid]  = name_el.text if name_el is not None else "Unknown"
        anode_el = link.find("ANode")
        bnode_el = link.find("BNode")
        link_anode[lid] = anode_el.text if anode_el is not None else None
        link_bnode[lid] = bnode_el.text if bnode_el is not None else None

    # nodes.xml: node_id → lat, lon
    node_lat = {}
    node_lon = {}
    for node in ET.parse(nodes_path).getroot():
        nid = node.find("ID").text
        node_lat[nid] = float(node.find("Latitude").text)
        node_lon[nid] = float(node.find("Longitude").text)

    segs = {}
    for sid in seg_link:
        lid   = seg_link[sid]
        anode = link_anode.get(lid)
        bnode = link_bnode.get(lid)
        lats, lons = [], []
        for nid in (anode, bnode):
            if nid and nid in node_lat:
                lats.append(node_lat[nid])
                lons.append(node_lon[nid])

        segs[sid] = {
            "name":      link_name.get(lid, "Unknown"),
            "lat":       float(np.mean(lats)) if lats else None,
            "lon":       float(np.mean(lons)) if lons else None,
            "potential": seg_lanes.get(sid, 1) * seg_speed.get(sid, 0),
        }
    return segs


# ---------------------------------------------------------------------------
# Scenario loading from SQLite
# ---------------------------------------------------------------------------

def load_blocked_segments(db_path: Path, scenario_ids: set,
                           output_in_seconds: bool, drop_zero_t90: bool) -> dict:
    """Load blocked segment ID lists for a specific set of scenario IDs.

    Returns
    -------
    dict: {scenario_id (int): [blocked_segment_id, ...]}
    """
    conn = sqlite3.connect(db_path)
    placeholders = ",".join("?" * len(scenario_ids))
    query = (
        f"SELECT id, input, output_90 FROM scenarios "
        f"WHERE id IN ({placeholders})"
    )
    rows = conn.execute(query, list(scenario_ids)).fetchall()
    conn.close()

    result = {}
    for row in rows:
        sid    = row[0]
        t90    = row[2]
        if drop_zero_t90 and (t90 is None or t90 == 0):
            continue
        blocked = pickle.loads(row[1])
        result[sid] = blocked
    return result


# ---------------------------------------------------------------------------
# Frequency analysis
# ---------------------------------------------------------------------------

def count_frequencies(scenario_segments: dict) -> Counter:
    """Count how many scenarios each segment appears in."""
    counter = Counter()
    for segs in scenario_segments.values():
        counter.update(segs)
    return counter


def build_freq_df(counter: Counter, network: dict, n_scenarios: int) -> pd.DataFrame:
    """Build a DataFrame with segment frequency, names, and coordinates."""
    rows = []
    for seg_id, count in counter.most_common():
        info = network.get(seg_id, {})
        rows.append({
            "segment_id":   seg_id,
            "road_name":    info.get("name", "Unknown"),
            "frequency":    count,
            "pct_scenarios": round(100.0 * count / n_scenarios, 2) if n_scenarios else 0,
            "lat":          info.get("lat"),
            "lon":          info.get("lon"),
            "potential":    info.get("potential"),
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["segment_id", "road_name", "frequency", "pct_scenarios",
                 "lat", "lon", "potential"]
    )


def aggregate_by_road(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Sum frequencies across segments sharing the same road name."""
    if df.empty:
        return df
    grp = (df.groupby("road_name")
             .agg(total_freq=("frequency", "sum"),
                  n_segments=("segment_id", "count"),
                  mean_lat=("lat", "mean"),
                  mean_lon=("lon", "mean"),
                  mean_potential=("potential", "mean"))
             .reset_index()
             .sort_values("total_freq", ascending=False)
             .head(top_n))
    return grp


# ---------------------------------------------------------------------------
# CART / RF scenario loading
# ---------------------------------------------------------------------------

def load_cart_rf_discovered_ids(key: str) -> tuple:
    """Load scenario IDs predicted as critical by CART and RF models.

    Reads {key}_cart_results.csv and {key}_rf_results.csv from the baselines
    directory and extracts IDs where predicted_critical == True.

    Returns
    -------
    (cart_ids, rf_ids) — each a set of integer scenario IDs
    """
    cart_ids: set = set()
    rf_ids:   set = set()

    for method, ids_set in [("cart", cart_ids), ("rf", rf_ids)]:
        path = BASELINES_DIR / f"{key}_{method}_results.csv"
        if not path.exists():
            print(f"  WARN: {path.name} not found — {method.upper()} heatmap skipped")
            continue
        df = pd.read_csv(path)
        discovered = df.loc[df["predicted_critical"] == True, "id"]
        ids_set.update(discovered.tolist())
        print(f"  {method.upper()} discovered scenarios: {len(ids_set):,}")

    return cart_ids, rf_ids


# ---------------------------------------------------------------------------
# Outputs: road name mapping CSV
# ---------------------------------------------------------------------------

def save_road_name_mapping(sim_type: str, network: dict):
    """Write a flat segment → road name CSV for reference."""
    rows = [
        {"segment_id": sid, "road_name": info["name"],
         "lat": info.get("lat"), "lon": info.get("lon"),
         "potential": info.get("potential")}
        for sid, info in network.items()
    ]
    out = SPATIAL_DIR / f"road_name_mapping_{sim_type}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  Saved road name mapping: {out.name} ({len(rows):,} segments)")


# ---------------------------------------------------------------------------
# Outputs: figures
# ---------------------------------------------------------------------------

def plot_top_segments(zprim_grp: pd.DataFrame, prim_grp: pd.DataFrame,
                      key: str, top_n: int, out_path: Path):
    """Horizontal bar chart comparing top road names for Z-PRIM vs standard PRIM."""
    fig, axes = plt.subplots(1, 2, figsize=(16, max(5, top_n * 0.45)))
    fig.suptitle(f"Top {top_n} Road Segments by Scenario Frequency — {key}",
                 fontsize=13, fontweight="bold")

    for ax, grp, title, color in [
        (axes[0], zprim_grp, "Z-PRIM (surprise-driven)", "#2166ac"),
        (axes[1], prim_grp,  "Standard PRIM (criticality-driven)", "#d6604d"),
    ]:
        if grp.empty:
            ax.set_title(f"{title}\n(no data)")
            continue
        names = grp["road_name"].tolist()[::-1]
        freqs = grp["total_freq"].tolist()[::-1]
        bars  = ax.barh(names, freqs, color=color, alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Number of discovered scenarios containing segment")
        ax.bar_label(bars, padding=3, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


def plot_spatial_scatter(zprim_df: pd.DataFrame, prim_df: pd.DataFrame,
                         key: str, out_path: Path):
    """Scatter plot of segment centroids sized/colored by discovery frequency."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Spatial Distribution of Discovered Segments — {key}",
                 fontsize=13, fontweight="bold")

    for ax, df, title, cmap in [
        (axes[0], zprim_df, "Z-PRIM", "Blues"),
        (axes[1], prim_df,  "Standard PRIM", "Reds"),
    ]:
        valid = df.dropna(subset=["lat", "lon"])
        if valid.empty:
            ax.set_title(f"{title}\n(no coordinates)")
            continue
        sc = ax.scatter(
            valid["lon"], valid["lat"],
            s=np.clip(valid["pct_scenarios"] * 8, 4, 200),
            c=valid["pct_scenarios"],
            cmap=cmap, alpha=0.75, edgecolors="none",
        )
        plt.colorbar(sc, ax=ax, label="% of discovered scenarios")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


def plot_cross_tool_comparison(cross_data: dict, top_n: int, out_path: Path):
    """Bar chart showing top Z-PRIM roads for each simulator side by side."""
    sims = list(cross_data.keys())
    if len(sims) < 2:
        return

    fig, axes = plt.subplots(1, len(sims),
                              figsize=(9 * len(sims), max(5, top_n * 0.45)))
    fig.suptitle(f"Cross-Tool Z-PRIM: Top {top_n} Roads by Simulator",
                 fontsize=13, fontweight="bold")

    colors = ["#2166ac", "#4dac26", "#8073ac", "#e08214"]
    for ax, sim_label, color in zip(axes, sims, colors):
        grp = cross_data[sim_label]
        if grp.empty:
            ax.set_title(sim_label)
            continue
        names = grp["road_name"].tolist()[::-1]
        freqs = grp["total_freq"].tolist()[::-1]
        bars  = ax.barh(names, freqs, color=color, alpha=0.85)
        ax.set_title(sim_label, fontsize=11)
        ax.set_xlabel("Scenario frequency")
        ax.bar_label(bars, padding=3, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Method heatmap (KDE comparison across all 4 methods)
# ---------------------------------------------------------------------------

def plot_method_heatmaps(method_dfs: dict, key: str, full_network: dict,
                         out_path: Path):
    """2×2 Gaussian KDE heatmap comparing spatial discovery across 4 methods.

    Each panel shows where discovered segment centroids concentrate, weighted
    by how often each segment appears across discovered scenarios. The full
    network is drawn in light gray as a geographic reference.

    Parameters
    ----------
    method_dfs : dict
        Keys are display labels ("Z-PRIM", "Standard PRIM", "CART", "RF");
        values are per-segment frequency DataFrames (must have lat, lon, frequency).
    key : str
        Dataset key for the figure title.
    full_network : dict
        Complete network dict {seg_id: {"lat", "lon", ...}} for background.
    out_path : Path
        Output PNG path.
    """
    from scipy.stats import gaussian_kde

    # --- Background: all network segment centroids ---
    bg_lons, bg_lats = [], []
    for info in full_network.values():
        if info.get("lat") is not None and info.get("lon") is not None:
            bg_lons.append(info["lon"])
            bg_lats.append(info["lat"])

    if not bg_lons:
        print("  WARN: no network coordinates — heatmap skipped")
        return

    lon_min, lon_max = min(bg_lons), max(bg_lons)
    lat_min, lat_max = min(bg_lats), max(bg_lats)

    # Fine grid for KDE evaluation
    GRID_RES = 200
    grid_lon = np.linspace(lon_min, lon_max, GRID_RES)
    grid_lat = np.linspace(lat_min, lat_max, GRID_RES)
    XX, YY   = np.meshgrid(grid_lon, grid_lat)
    positions = np.vstack([XX.ravel(), YY.ravel()])

    method_order = ["Z-PRIM", "Standard PRIM", "CART", "RF"]
    cmaps        = ["Blues",  "Reds",           "Greens", "Purples"]
    titles       = [
        "Z-PRIM (surprise-driven)",
        "Standard PRIM (criticality-driven)",
        "CART",
        "Random Forest",
    ]

    # --- Compute Z-PRIM exclusive bounding box ---
    # Find segments where Z-PRIM's normalized frequency exceeds the maximum
    # normalized frequency across all baseline methods. This isolates the
    # geographic region that Z-PRIM uniquely concentrates on — which will
    # appear empty or sparse in the baseline panels, making the contrast clear.
    zprim_bbox = None
    zprim_df = method_dfs.get("Z-PRIM")
    baseline_dfs = {k: method_dfs[k] for k in ("Standard PRIM", "CART", "RF")
                    if method_dfs.get(k) is not None}
    if zprim_df is not None and not zprim_df.empty and baseline_dfs:
        zvalid = zprim_df.dropna(subset=["lat", "lon"])
        zvalid = zvalid[zvalid["frequency"] > 0].copy()
        if len(zvalid) >= 3:
            # Normalize Z-PRIM frequencies to [0, 1]
            zmax = zvalid["frequency"].max()
            zvalid["norm_freq"] = zvalid["frequency"] / zmax

            # For each segment, find its max normalized frequency across baselines
            baseline_norm: dict = {}
            for bdf in baseline_dfs.values():
                if bdf is None or bdf.empty:
                    continue
                bmax = bdf["frequency"].max()
                for _, row in bdf.iterrows():
                    sid = row["segment_id"]
                    val = row["frequency"] / bmax
                    baseline_norm[sid] = max(baseline_norm.get(sid, 0.0), val)

            zvalid["baseline_max"] = zvalid["segment_id"].map(
                lambda s: baseline_norm.get(s, 0.0)
            )
            # Exclusive score: how much more prominent in Z-PRIM than any baseline
            zvalid["exclusive"] = zvalid["norm_freq"] - zvalid["baseline_max"]
            zhot = zvalid[zvalid["exclusive"] > 0].nlargest(
                max(3, len(zvalid) // 2), "exclusive"
            )
            if len(zhot) >= 2:
                pad_lon = max((zhot["lon"].max() - zhot["lon"].min()) * 0.15, 0.01)
                pad_lat = max((zhot["lat"].max() - zhot["lat"].min()) * 0.15, 0.005)
                zprim_bbox = dict(
                    lon0=zhot["lon"].min() - pad_lon,
                    lon1=zhot["lon"].max() + pad_lon,
                    lat0=zhot["lat"].min() - pad_lat,
                    lat1=zhot["lat"].max() + pad_lat,
                )
                print(f"  Z-PRIM exclusive bbox: "
                      f"lon [{zprim_bbox['lon0']:.4f}, {zprim_bbox['lon1']:.4f}]  "
                      f"lat [{zprim_bbox['lat0']:.4f}, {zprim_bbox['lat1']:.4f}]  "
                      f"({len(zhot)} exclusive segments)")

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    fig.suptitle(
        f"Spatial Discovery Heatmaps — {key}\n"
        "(segment centroids weighted by discovery frequency)",
        fontsize=13, fontweight="bold",
    )

    for ax, method_label, cmap, title in zip(
        axes.flat, method_order, cmaps, titles
    ):
        # Gray background — full road network
        ax.scatter(bg_lons, bg_lats, s=0.4, c="lightgray", alpha=0.4,
                   zorder=1, rasterized=True)

        df = method_dfs.get(method_label)
        if df is None or df.empty:
            ax.set_title(f"{title}\n(no data)", fontsize=10)
            _style_map_ax(ax)
            continue

        valid = df.dropna(subset=["lat", "lon"]).copy()
        valid = valid[valid["frequency"] > 0]

        if len(valid) < 5:
            ax.set_title(f"{title}\n(too few segments)", fontsize=10)
            _style_map_ax(ax)
            continue

        # Weight KDE by frequency: repeat centroid coordinates
        freqs   = valid["frequency"].values.astype(int)
        lons_wt = np.repeat(valid["lon"].values, freqs)
        lats_wt = np.repeat(valid["lat"].values, freqs)

        try:
            kde = gaussian_kde(np.vstack([lons_wt, lats_wt]),
                               bw_method="silverman")
            Z = kde(positions).reshape(XX.shape)
            # Mask very low-density regions so background stays visible
            Z_thresh = np.percentile(Z, 40)
            Z_masked = np.where(Z > Z_thresh, Z, np.nan)
            ax.contourf(XX, YY, Z_masked, levels=12, cmap=cmap,
                        alpha=0.80, zorder=2)
            # Thin contour lines for structure
            ax.contour(XX, YY, Z, levels=6, colors="k",
                       linewidths=0.3, alpha=0.25, zorder=3)
        except Exception as exc:
            # Fallback to scatter if KDE fails (e.g., all identical points)
            print(f"  WARN: KDE failed for {method_label} ({exc}), using scatter")
            ax.scatter(
                valid["lon"], valid["lat"],
                s=np.clip(valid["frequency"] * 4, 6, 150),
                c=valid["frequency"], cmap=cmap, alpha=0.75,
                edgecolors="none", zorder=2,
            )

        # Dashed bounding box marking the Z-PRIM cluster on every panel
        if zprim_bbox is not None:
            from matplotlib.patches import FancyArrowPatch, Rectangle
            rect = Rectangle(
                (zprim_bbox["lon0"], zprim_bbox["lat0"]),
                zprim_bbox["lon1"] - zprim_bbox["lon0"],
                zprim_bbox["lat1"] - zprim_bbox["lat0"],
                linewidth=1.5, edgecolor="black", facecolor="none",
                linestyle="--", zorder=5,
            )
            ax.add_patch(rect)
            # Label only on the baseline panels so it doesn't obscure Z-PRIM's KDE
            if method_label != "Z-PRIM":
                cx = (zprim_bbox["lon0"] + zprim_bbox["lon1"]) / 2
                cy = zprim_bbox["lat1"]
                ax.text(cx, cy, "Z-PRIM\ncluster", ha="center", va="bottom",
                        fontsize=7.5, color="black", style="italic",
                        zorder=6,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec="none", alpha=0.7))

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        _style_map_ax(ax)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


def plot_contrast_overlay(method_dfs: dict, key: str, full_network: dict,
                          out_path: Path):
    """Single-panel contrast: combined baseline KDE (red) vs Z-PRIM KDE (blue).

    All three baseline methods are pooled into one red layer so the reader
    sees the full extent of conventional discovery. Z-PRIM is overlaid in
    blue, immediately showing which areas it shares with the baselines and
    — more importantly — which high-SP areas it avoids entirely.
    """
    from scipy.stats import gaussian_kde
    from matplotlib.lines import Line2D

    # Background network
    bg_lons, bg_lats = [], []
    for info in full_network.values():
        if info.get("lat") is not None and info.get("lon") is not None:
            bg_lons.append(info["lon"])
            bg_lats.append(info["lat"])
    if not bg_lons:
        print("  WARN: no network coordinates — contrast overlay skipped")
        return

    lon_min, lon_max = min(bg_lons), max(bg_lons)
    lat_min, lat_max = min(bg_lats), max(bg_lats)

    GRID_RES = 200
    grid_lon = np.linspace(lon_min, lon_max, GRID_RES)
    grid_lat = np.linspace(lat_min, lat_max, GRID_RES)
    XX, YY   = np.meshgrid(grid_lon, grid_lat)
    positions = np.vstack([XX.ravel(), YY.ravel()])

    def build_kde_surface(df):
        """Return normalized KDE surface array, or None if insufficient data."""
        if df is None or df.empty:
            return None
        valid = df.dropna(subset=["lat", "lon"])
        valid = valid[valid["frequency"] > 0]
        if len(valid) < 3:
            return None
        freqs   = valid["frequency"].values.astype(int)
        lons_wt = np.repeat(valid["lon"].values, freqs)
        lats_wt = np.repeat(valid["lat"].values, freqs)
        try:
            kde = gaussian_kde(np.vstack([lons_wt, lats_wt]),
                               bw_method="silverman")
            Z = kde(positions).reshape(XX.shape)
            return Z / Z.max()   # normalize to [0, 1]
        except Exception:
            return None

    # Pool baseline frequencies: sum across PRIM, CART, RF per segment
    baseline_labels = ["Standard PRIM", "CART", "RF"]
    combined_rows = []
    for label in baseline_labels:
        df = method_dfs.get(label)
        if df is not None and not df.empty:
            combined_rows.append(df[["segment_id", "lat", "lon", "frequency"]])
    baseline_surface = None
    if combined_rows:
        combined = (pd.concat(combined_rows)
                    .groupby(["segment_id", "lat", "lon"], dropna=False)
                    .agg(frequency=("frequency", "sum"))
                    .reset_index())
        baseline_surface = build_kde_surface(combined)

    zprim_surface = build_kde_surface(method_dfs.get("Z-PRIM"))

    if baseline_surface is None and zprim_surface is None:
        print("  WARN: no KDE data for contrast overlay — skipped")
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.suptitle(
        f"Spatial Discovery Contrast — {key}\n"
        "Baseline methods (red) vs. Z-PRIM (blue)",
        fontsize=12, fontweight="bold",
    )

    # Gray road network
    ax.scatter(bg_lons, bg_lats, s=0.4, c="lightgray", alpha=0.4,
               zorder=1, rasterized=True)

    thresh = 40   # percentile below which KDE is masked

    if baseline_surface is not None:
        bm = np.percentile(baseline_surface, thresh)
        b_masked = np.where(baseline_surface > bm, baseline_surface, np.nan)
        ax.contourf(XX, YY, b_masked, levels=10, cmap="Reds",
                    alpha=0.60, zorder=2)
        ax.contour(XX, YY, baseline_surface, levels=5, colors="#b2182b",
                   linewidths=0.4, alpha=0.30, zorder=3)

    if zprim_surface is not None:
        zm = np.percentile(zprim_surface, thresh)
        z_masked = np.where(zprim_surface > zm, zprim_surface, np.nan)
        ax.contourf(XX, YY, z_masked, levels=10, cmap="Blues",
                    alpha=0.75, zorder=4)
        ax.contour(XX, YY, zprim_surface, levels=5, colors="#2166ac",
                   linewidths=0.5, alpha=0.40, zorder=5)

    # Legend
    legend_elements = [
        Line2D([0], [0], color="#b2182b", lw=6, alpha=0.6,
               label="Baselines (PRIM + CART + RF)"),
        Line2D([0], [0], color="#2166ac", lw=6, alpha=0.75,
               label="Z-PRIM"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10,
              framealpha=0.85)

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    _style_map_ax(ax)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


def _style_map_ax(ax):
    """Apply consistent map-axis styling."""
    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude",  fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------------------
# Per-dataset processing
# ---------------------------------------------------------------------------

def process_dataset(key: str, cfg: dict, top_n: int, networks: dict):
    """Run frequency analysis for one dataset.

    Returns
    -------
    (zprim_df, prim_df, cart_df, rf_df) — per-segment frequency DataFrames;
    any may be None if discovery files are missing.
    """
    print(f"\n{'='*60}")
    print(f"Dataset: {key}  [{cfg['label']}]")
    print(f"{'='*60}")

    zprim_path = PPRIM_DIR     / f"{key}_pprim_discovered.csv"
    prim_path  = BASELINES_DIR / f"{key}_prim_discovered.csv"

    for p in (zprim_path, prim_path):
        if not p.exists():
            print(f"  SKIP — file not found: {p.name}")
            return None, None, None, None

    zprim_ids = set(pd.read_csv(zprim_path)["id"].tolist())
    prim_ids  = set(pd.read_csv(prim_path)["id"].tolist())
    print(f"  Z-PRIM scenarios: {len(zprim_ids):,}")
    print(f"  PRIM scenarios:   {len(prim_ids):,}")

    # CART and RF discovered IDs
    cart_ids, rf_ids = load_cart_rf_discovered_ids(key)

    # Load blocked segments from DB (fetch all sets at once)
    all_ids = zprim_ids | prim_ids | cart_ids | rf_ids
    seg_map = load_blocked_segments(
        cfg["db"], all_ids,
        output_in_seconds=cfg["output_in_seconds"],
        drop_zero_t90=cfg["drop_zero_t90"],
    )

    zprim_segs = {sid: seg_map[sid] for sid in zprim_ids if sid in seg_map}
    prim_segs  = {sid: seg_map[sid] for sid in prim_ids  if sid in seg_map}
    cart_segs  = {sid: seg_map[sid] for sid in cart_ids  if sid in seg_map}
    rf_segs    = {sid: seg_map[sid] for sid in rf_ids    if sid in seg_map}

    network = networks[cfg["sim_type"]]

    zprim_counter = count_frequencies(zprim_segs)
    prim_counter  = count_frequencies(prim_segs)
    cart_counter  = count_frequencies(cart_segs)
    rf_counter    = count_frequencies(rf_segs)

    zprim_df = build_freq_df(zprim_counter, network, len(zprim_segs))
    prim_df  = build_freq_df(prim_counter,  network, len(prim_segs))
    cart_df  = build_freq_df(cart_counter,  network, len(cart_segs))
    rf_df    = build_freq_df(rf_counter,    network, len(rf_segs))

    # Save CSVs
    for label, df in [
        ("zprim", zprim_df), ("prim", prim_df),
        ("cart",  cart_df),  ("rf",   rf_df),
    ]:
        out = SPATIAL_DIR / f"{key}_{label}_segment_freq.csv"
        df.to_csv(out, index=False)
        print(f"  Saved: {out.name}  ({len(df)} unique segments)")

    # Aggregate by road name for display and plotting
    zprim_grp = aggregate_by_road(zprim_df, top_n)
    prim_grp  = aggregate_by_road(prim_df,  top_n)

    print(f"\n  Top {min(top_n, 10)} Z-PRIM roads:")
    for _, row in zprim_grp.head(10).iterrows():
        print(f"    {row['road_name']:<42} {int(row['total_freq']):>4} scenarios")

    print(f"\n  Top {min(top_n, 10)} Standard PRIM roads:")
    for _, row in prim_grp.head(10).iterrows():
        print(f"    {row['road_name']:<42} {int(row['total_freq']):>4} scenarios")

    # Bar chart and scatter figures (Z-PRIM vs PRIM)
    plot_top_segments(zprim_grp, prim_grp, key, top_n,
                      SPATIAL_DIR / f"{key}_top_segments.png")
    plot_spatial_scatter(zprim_df, prim_df, key,
                         SPATIAL_DIR / f"{key}_spatial_scatter.png")

    # 4-method KDE heatmap and single-panel contrast overlay
    method_dfs = {
        "Z-PRIM":        zprim_df,
        "Standard PRIM": prim_df,
        "CART":          cart_df,
        "RF":            rf_df,
    }
    plot_method_heatmaps(method_dfs, key, network,
                         SPATIAL_DIR / f"{key}_method_heatmaps.png")
    plot_contrast_overlay(method_dfs, key, network,
                          SPATIAL_DIR / f"{key}_contrast_overlay.png")

    return zprim_df, prim_df, cart_df, rf_df


# ---------------------------------------------------------------------------
# Cross-tool comparison
# ---------------------------------------------------------------------------

_ABBREV = {
    " ROAD": " RD", " HIGHWAY": " HWY", " BOULEVARD": " BLVD",
    " AVENUE": " AVE", " DRIVE": " DR", " STREET": " ST",
    " LANE": " LN", " COURT": " CT", " PLACE": " PL",
    " EXPRESSWAY": " EXPWY", " FREEWAY": " FWY",
}


def _normalize_road_name(name: str) -> str:
    """Uppercase and abbreviate road suffixes for cross-tool matching."""
    n = name.upper().strip()
    for full, abbrev in _ABBREV.items():
        if n.endswith(full):
            n = n[: -len(full)] + abbrev
    return n


def build_cross_tool_comparison(results: dict, top_n: int, networks: dict):
    """Identify road names in top-N Z-PRIM results for both simulators.

    Uses normalized road names (uppercase + standard abbreviations) to match
    names across Ladris ("Dog Bar Road") and Fleet ("DOG BAR RD") conventions.
    """
    print(f"\n{'='*60}")
    print("Cross-Tool Z-PRIM Spatial Agreement")
    print(f"{'='*60}")

    from datasets import DATASET_REGISTRY

    # Accumulate aggregated top roads per simulator type
    sim_norm_roads: dict[str, set]        = {}  # sim_type → set of normalised names
    sim_orig_roads: dict[str, dict]       = {}  # sim_type → {norm_name: orig_name}
    cross_data:     dict[str, pd.DataFrame] = {}  # display_label → top-road df

    for key, (zprim_df, _) in results.items():
        if zprim_df is None or zprim_df.empty:
            continue
        sim_type = DATASET_REGISTRY[key]["sim_type"]
        label    = DATASET_REGISTRY[key]["label"]

        grp = aggregate_by_road(zprim_df, top_n)

        # Build normalised-name → original-name mapping
        norm_map = {_normalize_road_name(r): r for r in grp["road_name"]}

        if sim_type not in sim_norm_roads:
            sim_norm_roads[sim_type] = set(norm_map.keys())
            sim_orig_roads[sim_type] = norm_map
            cross_data[label]        = grp
        else:
            # Merge datasets of the same simulator type (conv1 + conv2)
            sim_norm_roads[sim_type] |= set(norm_map.keys())
            sim_orig_roads[sim_type].update(norm_map)
            prev_label = [k for k, v in cross_data.items()
                          if DATASET_REGISTRY.get(
                              next((dk for dk in results if
                                    DATASET_REGISTRY[dk]["label"] == k), None),
                              {}).get("sim_type") == sim_type]
            if prev_label:
                existing = cross_data[prev_label[0]]
                merged = (pd.concat([existing, grp])
                          .groupby("road_name")
                          .agg(total_freq=("total_freq", "sum"),
                               n_segments=("n_segments", "sum"),
                               mean_lat=("mean_lat", "mean"),
                               mean_lon=("mean_lon", "mean"),
                               mean_potential=("mean_potential", "mean"))
                          .reset_index()
                          .sort_values("total_freq", ascending=False)
                          .head(top_n))
                cross_data[f"{sim_type.capitalize()} (combined)"] = merged
            else:
                cross_data[label] = grp

    # Find shared normalised names across simulator types
    types = list(sim_norm_roads.keys())
    if len(types) >= 2:
        shared_norm = sim_norm_roads[types[0]] & sim_norm_roads[types[1]]
        print(f"\nRoads in top-{top_n} Z-PRIM for BOTH {types[0]} (Evac-1) and {types[1]} (Fleet):")
        rows = []
        if shared_norm:
            for norm in sorted(shared_norm):
                ladris_name = sim_orig_roads[types[0]].get(norm, norm)
                fleet_name  = sim_orig_roads[types[1]].get(norm, norm)
                print(f"  ✓ {ladris_name:<35}  [Fleet: {fleet_name}]")
                rows.append({"road_name_normalized": norm,
                             "ladris_name": ladris_name,
                             "fleet_name": fleet_name})
        else:
            print("  (no overlap at this top_n — try increasing --top_n)")

        pd.DataFrame(rows).to_csv(SPATIAL_DIR / "cross_tool_top_roads.csv", index=False)
        print(f"\nSaved: cross_tool_top_roads.csv")
    else:
        print("  Only one simulator type in results — no cross-tool comparison.")

    # Plot
    if len(cross_data) >= 2:
        plot_cross_tool_comparison(
            cross_data, top_n,
            SPATIAL_DIR / "cross_tool_comparison.png"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    from datasets import add_datasets_arg, get_dataset_config

    parser = argparse.ArgumentParser(
        description="Segment frequency analysis for Z-PRIM and standard PRIM"
    )
    parser.add_argument(
        "--datasets", nargs="+", metavar="KEY",
        default=DEFAULT_SPATIAL_DATASETS,
        help=f"Dataset keys (default: {DEFAULT_SPATIAL_DATASETS})",
    )
    parser.add_argument(
        "--top_n", type=int, default=15,
        help="Number of top road names to show/plot (default: 15)",
    )
    args = parser.parse_args()

    SPATIAL_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-load networks, cache by sim_type, save road name mappings
    networks: dict = {}
    mapping_saved: set = set()
    for key in args.datasets:
        cfg      = get_dataset_config(key)
        sim_type = cfg["sim_type"]
        if sim_type not in networks:
            print(f"\nLoading {sim_type} network...")
            if sim_type == "ladris":
                net = load_ladris_network_full(cfg["network_path"])
            else:
                net = load_fleet_network_full(cfg["segments_path"])
            networks[sim_type] = net
        if sim_type not in mapping_saved:
            save_road_name_mapping(sim_type, networks[sim_type])
            mapping_saved.add(sim_type)

    # Process each dataset
    results: dict = {}
    for key in args.datasets:
        cfg = get_dataset_config(key)
        zprim_df, prim_df, cart_df, rf_df = process_dataset(
            key, cfg, args.top_n, networks
        )
        results[key] = (zprim_df, prim_df)

    # Cross-tool spatial agreement (uses Z-PRIM DFs)
    build_cross_tool_comparison(results, args.top_n, networks)

    print("\nDone.")


if __name__ == "__main__":
    main()
