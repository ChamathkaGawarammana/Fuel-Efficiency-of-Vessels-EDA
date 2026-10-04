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
node_degree = dict(G.degree())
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
# STEP 3: Three weather scenarios - same values as your fuel
# predictor app's Calm/Typical/Rough presets. Wind values are in
# m/s here (converted to knots below, matching how the model trained).
# ============================================================
SCENARIOS = {
    "Calm": {
        'wind_speed': 2.0, 'wind_gusts': 3.0, 'wind_dir': 90,
        'wave_height': 0.5, 'wave_dir': 90,
        'swell_height': 0.4, 'swell_dir': 90,
        'current_speed': 0.2, 'current_dir': 90,
    },
    "Typical": {
        'wind_speed': 5.0, 'wind_gusts': 6.0, 'wind_dir': 85,
        'wave_height': 1.5, 'wave_dir': 95,
        'swell_height': 1.2, 'swell_dir': 100,
        'current_speed': 0.5, 'current_dir': 180,
    },
    "Rough": {
        'wind_speed': 15.0, 'wind_gusts': 20.0, 'wind_dir': 270,
        'wave_height': 4.5, 'wave_dir': 280,
        'swell_height': 3.5, 'swell_dir': 275,
        'current_speed': 1.5, 'current_dir': 200,
    },
}

# Wave/swell period columns aren't in the app's presets - use training
# data averages for these, same approach as route_graph.py already used
training_df = pd.read_csv(os.path.join(DATA_FOLDER, "engine_propulsion_weather_dataset.csv"))
TYPICAL_PERIODS = {
    'Weather_SwellWavePeakPeriod': training_df['Weather_SwellWavePeakPeriod'].mean(),
    'Weather_SwellWavePeriod': training_df['Weather_SwellWavePeriod'].mean(),
    'Weather_WavePeriod': training_df['Weather_WavePeriod'].mean(),
    'Environment_SeaFloorDepth': training_df['Environment_SeaFloorDepth'].mean(),
}


def build_scenario_features(lat1, lon1, lat2, lon2, speed_knots, scenario):
    heading = calculate_bearing(lat1, lon1, lat2, lon2)
    shaft_power = estimate_shaft_power(speed_knots)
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
        feature_rows.append(build_scenario_features(lat1, lon1, lat2, lon2, speed, scenario_weather))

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