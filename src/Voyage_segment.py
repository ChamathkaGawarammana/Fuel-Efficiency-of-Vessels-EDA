"""
Step 1-3 (corrected): clean, combine, and compute distance/speed for
all 5000 AIS files into voyage segments.

Fixes the GPS-jitter distance inflation found during QA: tiny position
jumps recorded while a vessel is nearly stationary (anchored, in port)
are no longer counted as real travel distance.

Output has the same shape as your earlier ais_voyage_segments.csv, plus:
  - corrected (jitter-filtered) total_distance_km
  - start_lat / start_lon / end_lat / end_lon, needed later for the
    route graph (step 6)
"""

import glob
import os
import numpy as np
import pandas as pd

# ============================================================
# CONFIG - confirmed from your file's actual headers:
# MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading, VesselType,
# Status, TrackID. Only the five below are used; COG, Heading,
# VesselType, Status and TrackID are ignored and never loaded.
# ============================================================
FOLDER_PATH = r"D:\Chama\3rd year project dataset\Final Cargo dataset"

MMSI_COL = "MMSI"          # vessel ID column (falls back to filename if missing)
TIME_COL = "BaseDateTime"  # timestamp column
LAT_COL = "LAT"
LON_COL = "LON"
SOG_COL = "SOG"            # speed over ground in knots (set to None if not present)

# Only these columns get loaded from each CSV - keeps 5000-file
# processing fast by skipping VesselType, Status, COG, Heading, TrackID
_WANTED_COLS = [c for c in [MMSI_COL, TIME_COL, LAT_COL, LON_COL, SOG_COL] if c]

# A new voyage segment starts when the time gap between two
# consecutive points for the same vessel is bigger than this (hours).
SEGMENT_GAP_HOURS = 6

# Any point-to-point movement implying a speed BELOW this (knots)
# is treated as GPS noise, not real travel, and ignored.
JITTER_SPEED_THRESHOLD_KNOTS = 0.5

# Any point-to-point movement implying a speed ABOVE this (knots) is
# treated as a bad GPS fix (a "teleport" glitch), and that point is
# dropped from the track entirely. 30 knots is well above normal
# cargo-ship speed.
MAX_PLAUSIBLE_SPEED_KNOTS = 30

OUTPUT_PATH = "ais_voyage_segments_fixed.csv"


# ============================================================
# Haversine distance, vectorized, returns kilometers
# ============================================================
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088  # Earth's radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def remove_speed_outliers(df):
    """Drop points whose implied speed from the previous point is
    physically impossible for a cargo ship (bad GPS fixes / glitches).
    Runs repeatedly, since removing one bad point can reveal another
    implausible gap next to it."""
    while True:
        dist_km = haversine_km(
            df[LAT_COL].shift(), df[LON_COL].shift(),
            df[LAT_COL], df[LON_COL]
        )
        time_diff_hours = df[TIME_COL].diff().dt.total_seconds() / 3600.0
        with np.errstate(divide="ignore", invalid="ignore"):
            implied_speed = np.where(time_diff_hours > 0, dist_km / time_diff_hours / 1.852, 0)

        bad_mask = implied_speed > MAX_PLAUSIBLE_SPEED_KNOTS
        if not bad_mask.any():
            break
        df = df[~bad_mask].reset_index(drop=True)
    return df


# ============================================================
# Process one vessel's file into voyage segments
# ============================================================
def process_file(filepath):
    df = pd.read_csv(filepath)
    cols_present = [c for c in _WANTED_COLS if c in df.columns]
    df = df[cols_present]

    missing = [c for c in [TIME_COL, LAT_COL, LON_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Found: {cols_present}")

    required_cols = [TIME_COL, LAT_COL, LON_COL]
    df = df.dropna(subset=required_cols)

    raw_sample = df[TIME_COL].iloc[0] if len(df) else None
    # Confirmed format from the actual file: '2021-04-08 09:11:44'
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    n_before_time_parse = len(df)
    df = df.dropna(subset=[TIME_COL])
    if n_before_time_parse > 0 and len(df) == 0:
        print(f"  WARNING: every timestamp failed to parse in {os.path.basename(filepath)}. "
              f"Raw example value: {raw_sample!r}")
        return []
    df = df[(df[LAT_COL].between(-90, 90)) & (df[LON_COL].between(-180, 180))]
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    if len(df) < 2:
        return []  # not enough points to form a segment

    df = remove_speed_outliers(df)  # drop GPS teleport glitches

    if len(df) < 2:
        return []  # everything left was noise

    if MMSI_COL in df.columns:
        try:
            vessel_id = int(df[MMSI_COL].iloc[0])  # avoids 2.05E+08-style values
        except (ValueError, TypeError):
            vessel_id = df[MMSI_COL].iloc[0]
    else:
        vessel_id = os.path.basename(filepath)

    time_diff_hours = df[TIME_COL].diff().dt.total_seconds() / 3600.0
    dist_km = haversine_km(
        df[LAT_COL].shift(), df[LON_COL].shift(),
        df[LAT_COL], df[LON_COL]
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        implied_speed_knots = np.where(time_diff_hours > 0, dist_km / time_diff_hours / 1.852, 0)

    # JITTER FIX: zero-out distance where the implied speed is just GPS noise
    dist_km_clean = np.where(implied_speed_knots < JITTER_SPEED_THRESHOLD_KNOTS, 0, dist_km)

    # New segment starts where the time gap is too large (or at the first point)
    new_segment = (time_diff_hours > SEGMENT_GAP_HOURS) | time_diff_hours.isna()

    # BOUNDARY FIX: the first point of every new segment was measured
    # against the LAST point of the PREVIOUS segment (shift/diff run on
    # the whole vessel file before segments are split). That cross-segment
    # jump is not real travel within this segment, so it must be zeroed.
    dist_km_clean = np.where(new_segment, 0, dist_km_clean)

    segment_id = new_segment.cumsum() - 1

    df["_segment_id"] = segment_id
    df["_dist_km_clean"] = dist_km_clean

    rows = []
    for seg_id, seg_df in df.groupby("_segment_id"):
        if len(seg_df) < 2:
            continue
        rows.append({
            "file": os.path.basename(filepath),
            "mmsi": vessel_id,
            "segment_id": seg_id,
            "n_points": len(seg_df),
            "start_time": seg_df[TIME_COL].iloc[0],
            "end_time": seg_df[TIME_COL].iloc[-1],
            "duration_hours": (seg_df[TIME_COL].iloc[-1] - seg_df[TIME_COL].iloc[0]).total_seconds() / 3600.0,
            "total_distance_km": seg_df["_dist_km_clean"].sum(),
            "start_lat": seg_df[LAT_COL].iloc[0],
            "start_lon": seg_df[LON_COL].iloc[0],
            "end_lat": seg_df[LAT_COL].iloc[-1],
            "end_lon": seg_df[LON_COL].iloc[-1],
            "avg_sog": seg_df[SOG_COL].mean() if SOG_COL and SOG_COL in seg_df.columns else None,
            "max_sog": seg_df[SOG_COL].max() if SOG_COL and SOG_COL in seg_df.columns else None,
        })
    return rows


# ============================================================
# Main: loop through all 5000 files
# ============================================================
def main():
    files = glob.glob(os.path.join(FOLDER_PATH, "*.csv"))
    print(f"Found {len(files)} files")

    all_rows = []
    for i, filepath in enumerate(files, 1):
        try:
            rows = process_file(filepath)
            all_rows.extend(rows)
        except Exception as e:
            print(f"Skipped {filepath}: {e}")

        if i % 100 == 0:
            print(f"Processed {i}/{len(files)} files...")

    result_df = pd.DataFrame(all_rows)
    result_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Done. {len(result_df)} segments saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()