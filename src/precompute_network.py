"""
Steps 1-4: precompute everything the final app needs - hub nodes, their
real place names, and fuel cost under 3 weather scenarios.

This is the SLOW part (rebuilds the graph, runs the model several
times). Run it ONCE. The actual app (built next) loads its saved
output instantly instead of repeating all this work on every click.

Run this in the SAME folder as route_graph.py.
"""

import os
import pickle
import pandas as pd
import networkx as nx
import reverse_geocoder as rg
from route_graph import (
    G, rf_model, feature_order, calculate_bearing,
    estimate_shaft_power, engineer_features, DATA_FOLDER,
)

OUTPUT_FILE = "precomputed_network.pkl"
N_HUBS = 30

# ============================================================
# STEP 1: Find the most-connected hub nodes - these are the real,
# frequently-used shipping hubs in your data
# ============================================================
# Only consider nodes in the SINGLE LARGEST connected piece of the network -
# guarantees every pair of hubs picked below actually has a path between them
undirected_check = G.to_undirected()
largest_component = max(nx.connected_components(undirected_check), key=len)
print(f"Largest connected component: {len(largest_component)} nodes "
      f"(restricting hub selection to this group)")

node_degree = {n: d for n, d in G.degree() if n in largest_component}
top_hubs = sorted(node_degree, key=node_degree.get, reverse=True)[:N_HUBS]
print(f"Top {N_HUBS} hub nodes identified by connection count")

# ============================================================
# STEP 2: Reverse geocode hub coordinates to real place names
# (fully offline - no internet or API key needed)
# ============================================================
hub_coords = [(G.nodes[n]['lat'], G.nodes[n]['lon']) for n in top_hubs]
# mode=1 = single-process - avoids a Windows multiprocessing bug
geocode_results = rg.search(hub_coords, mode=1)

# Merge duplicates: group by place name, keep the highest-connection
# node as the representative for each unique place (e.g. LA/Long Beach
# showed up as 4 separate nearby nodes - this collapses them to 1)
place_to_best_node = {}
for node_id, result in zip(top_hubs, geocode_results):
    place_name = f"{result['name']}, {result['cc']}"
    degree = node_degree[node_id]
    if place_name not in place_to_best_node or degree > place_to_best_node[place_name][1]:
        place_to_best_node[place_name] = (node_id, degree)

hub_names = {node_id: name for name, (node_id, degree) in place_to_best_node.items()}
top_hubs = list(hub_names.keys())  # update hub list to the deduplicated set

print(f"\nMerged {N_HUBS} candidate nodes down to {len(hub_names)} distinct places:")
for name, (node_id, degree) in sorted(place_to_best_node.items(), key=lambda x: -x[1][1]):
    print(f"  {name}  -  {degree} connections  [{node_id}]")

# ============================================================
# STEP 3: Three weather scenarios, derived from REAL percentiles in
# your training data (not assumed values): Calm = 10th percentile,
# Typical = median, Rough = 90th percentile of actual recorded
# conditions. Direction fields use the mean (direction doesn't have
# a meaningful "calm vs rough" percentile the way intensity does).
# ============================================================
training_df = pd.read_csv(os.path.join(DATA_FOLDER, "engine_propulsion_weather_dataset.csv"))

PERCENTILES = {"Calm": 10, "Typical": 50, "Rough": 90}

def pct(col, p):
    return training_df[col].quantile(p / 100)

SCENARIOS = {}
for scenario_name, p in PERCENTILES.items():
    SCENARIOS[scenario_name] = {
        'wind_speed': pct('Weather_WindSpeed10M', p),  # m/s, converted to knots later
        'wind_gusts': pct('Weather_WindGusts10M', p),
        'wind_dir': training_df['Weather_WindDirection10M'].mean(),
        'wave_height': pct('Weather_WaveHeight', p),
        'wave_dir': training_df['Weather_WaveDirection'].mean(),
        'swell_height': pct('Weather_SwellWaveHeight', p),
        'swell_dir': training_df['Weather_SwellWaveDirection'].mean(),
        'current_speed': pct('Weather_OceanCurrentVelocity', p),
        'current_dir': training_df['Weather_OceanCurrentDirection'].mean(),
    }

print("\nScenario values derived from real data percentiles:")
for name, vals in SCENARIOS.items():
    print(f"  {name} (p{PERCENTILES[name]}): wind={vals['wind_speed']:.1f} m/s, "
          f"wave={vals['wave_height']:.2f} m, swell={vals['swell_height']:.2f} m")

# ============================================================
# Power scaling per scenario - DERIVED FROM REAL DATA, not guessed.
# Ships need more engine power to hold the SAME speed in rougher seas
# ("added resistance in waves"). We measure this directly: compare
# power-per-speed-cubed (removes the speed effect, isolating the
# weather effect) between genuinely calm-recorded rows and genuinely
# rough-recorded rows in your actual training data.
# ============================================================
_valid_speed = training_df['Ship_SpeedThroughWater'] > 1  # avoid near-zero speed blowing up the ratio
_power_per_speed3 = (
    training_df.loc[_valid_speed, 'Consumer_Total_ShaftPower']
    / (training_df.loc[_valid_speed, 'Ship_SpeedThroughWater'] ** 3)
)
_wave_height_valid = training_df.loc[_valid_speed, 'Weather_WaveHeight']

_wave_p10 = _wave_height_valid.quantile(0.10)
_wave_p90 = _wave_height_valid.quantile(0.90)

_typical_efficiency = _power_per_speed3.median()
_calm_efficiency = _power_per_speed3[_wave_height_valid <= _wave_height_valid.quantile(0.33)].median()
_rough_efficiency = _power_per_speed3[_wave_height_valid >= _wave_height_valid.quantile(0.67)].median()

POWER_SCENARIO_MULTIPLIER = {
    "Calm": _calm_efficiency / _typical_efficiency,
    "Typical": 1.0,
    "Rough": _rough_efficiency / _typical_efficiency,
}

print("\nPower scaling factors (derived from real data - how much more power")
print("ships actually needed at comparable speeds in rough vs calm recorded conditions):")
for name, factor in POWER_SCENARIO_MULTIPLIER.items():
    print(f"  {name}: {factor:.3f}x baseline power")

# Wave/swell period columns - use the median (50th percentile) regardless
# of scenario, since period isn't strongly tied to "how rough" conditions are
TYPICAL_PERIODS = {
    'Weather_SwellWavePeakPeriod': training_df['Weather_SwellWavePeakPeriod'].median(),
    'Weather_SwellWavePeriod': training_df['Weather_SwellWavePeriod'].median(),
    'Weather_WavePeriod': training_df['Weather_WavePeriod'].median(),
    'Environment_SeaFloorDepth': training_df['Environment_SeaFloorDepth'].median(),
}


def build_scenario_features(lat1, lon1, lat2, lon2, speed_knots, scenario, scenario_name):
    heading = calculate_bearing(lat1, lon1, lat2, lon2)
    # Base power estimate from the speed->power lookup, then scaled by
    # how much more/less power THIS scenario's conditions actually
    # require to hold that same speed (derived from real data above)
    base_shaft_power = estimate_shaft_power(speed_knots)
    shaft_power = base_shaft_power * POWER_SCENARIO_MULTIPLIER[scenario_name]
    raw_row = {
        'Consumer_Total_ShaftPower': shaft_power,
        'Propeller_Port_ShaftPower': shaft_power,
        'Propeller_Total_ShaftPower': shaft_power,
        'Ship_Bearing': heading,
        'Ship_Heading': heading,
        'Ship_SpeedOverGround': speed_knots,
        'Ship_SpeedThroughWater': speed_knots,
        'Weather_WindSpeed10M': scenario['wind_speed'] * 1.94384,
        'Weather_WindGusts10M': scenario['wind_gusts'] * 1.94384,
        'Weather_WindDirection10M': scenario['wind_dir'],
        'Weather_WaveHeight': scenario['wave_height'],
        'Weather_WaveDirection': scenario['wave_dir'],
        'Weather_SwellWaveHeight': scenario['swell_height'],
        'Weather_SwellWaveDirection': scenario['swell_dir'],
        'Weather_OceanCurrentVelocity': scenario['current_speed'],
        'Weather_OceanCurrentDirection': scenario['current_dir'],
        **TYPICAL_PERIODS,
    }
    return engineer_features(raw_row)


# ============================================================
# STEP 4: Compute fuel cost for every edge under all 3 scenarios
# (ONE batched prediction per scenario - not per edge, same lesson
# learned from the 15-minute slowdown earlier)
# ============================================================
edge_list = list(G.edges(data=True))

for scenario_name, scenario_weather in SCENARIOS.items():
    print(f"\nComputing fuel cost for '{scenario_name}' conditions across {len(edge_list)} edges...")
    feature_rows = []
    for u, v, data in edge_list:
        lat1, lon1 = G.nodes[u]['lat'], G.nodes[u]['lon']
        lat2, lon2 = G.nodes[v]['lat'], G.nodes[v]['lon']
        speed = data.get('avg_sog', 10.0)
        feature_rows.append(build_scenario_features(lat1, lon1, lat2, lon2, speed, scenario_weather, scenario_name))

    X_scenario = pd.DataFrame(feature_rows)[feature_order]
    fuel_rates = rf_model.predict(X_scenario)

    attr_name = f"fuel_cost_{scenario_name.lower()}"
    for (u, v, data), fuel_rate in zip(edge_list, fuel_rates):
        data[attr_name] = fuel_rate * data['duration_hours']

print("\nAll three scenario fuel costs computed and attached to the graph.")
print("Each edge now has: fuel_cost_calm, fuel_cost_typical, fuel_cost_rough")

# ============================================================
# Save everything the app needs, so it loads instantly
# ============================================================
with open(OUTPUT_FILE, "wb") as f:
    pickle.dump({
        'graph': G,
        'hub_nodes': top_hubs,
        'hub_names': hub_names,
    }, f)

print(f"\nSaved precomputed network to {OUTPUT_FILE}")
print("The app can now load this instantly instead of rebuilding everything.")