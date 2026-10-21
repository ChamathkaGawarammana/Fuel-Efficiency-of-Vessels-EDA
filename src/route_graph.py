"""

Step 6-8: turn AIS voyage segments into a route graph, then find the

lowest-cost path between two points using Dijkstra and A*.



Cost used: duration_hours (real data from your segments - no weather

assumptions needed). Distance is also stored on each edge so you can

switch to distance-based routing any time.

"""



import os

import math

import pandas as pd

import networkx as nx
import numpy as np
from xgboost import XGBRegressor



PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_FOLDER = os.environ.get("VESSEL_DATA_FOLDER", os.path.join(PROJECT_ROOT, "datasets", "cleaned"))

SEGMENTS_FILE = os.path.join(DATA_FOLDER, "ais_voyage_segments_fixed.csv")



# How finely to group nearby points into the same "node" (in degrees).

# 0.1 ~= 11 km at the equator. Smaller = more precise but more fragmented

# nodes; larger = coarser grouping but better-connected graph.

NODE_PRECISION = 0.1





def snap_to_node(lat, lon, precision=NODE_PRECISION):

    """Round coordinates so nearby points share the same node id."""

    snapped_lat = round(lat / precision) * precision

    snapped_lon = round(lon / precision) * precision

    return f"{snapped_lat:.2f}_{snapped_lon:.2f}"





def haversine_km(lat1, lon1, lat2, lon2):

    R = 6371.0088

    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1

    dlon = lon2 - lon1

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2

    return 2 * R * math.asin(math.sqrt(a))





# ============================================================

# 1. Load segments and build the graph

# ============================================================

if not os.path.isfile(SEGMENTS_FILE):
    raise FileNotFoundError(f"AIS segments CSV not found: {SEGMENTS_FILE}")
df = pd.read_csv(SEGMENTS_FILE)
required_segments = {'start_lat', 'start_lon', 'end_lat', 'end_lon', 'duration_hours', 'total_distance_km', 'avg_sog', 'mmsi'}
missing_segments = required_segments - set(df.columns)
if missing_segments:
    raise ValueError(f"AIS segments CSV missing columns: {sorted(missing_segments)}")
for col in required_segments - {'mmsi'}:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=['start_lat', 'start_lon', 'end_lat', 'end_lon', 'duration_hours', 'total_distance_km'])
df = df[(df['duration_hours'] > 0) & (df['total_distance_km'] > 0)
        & df['start_lat'].between(-90, 90) & df['end_lat'].between(-90, 90)
        & df['start_lon'].between(-180, 180) & df['end_lon'].between(-180, 180)]
if df.empty:
    raise ValueError('No valid AIS segments remain after filtering.')



G = nx.DiGraph()  # directed - a real voyage A->B doesn't guarantee B->A exists



for _, row in df.iterrows():

    start_node = snap_to_node(row['start_lat'], row['start_lon'])

    end_node = snap_to_node(row['end_lat'], row['end_lon'])



    if start_node == end_node:

        continue  # skip segments that snapped to the same point (no real movement)



    # Store real lat/lon on each node (first time we see it) - needed later for mapping

    if start_node not in G:

        G.add_node(start_node, lat=row['start_lat'], lon=row['start_lon'])

    if end_node not in G:

        G.add_node(end_node, lat=row['end_lat'], lon=row['end_lon'])



    # If multiple segments connect the same two nodes, keep the FASTEST one

    # as the edge (a real ship already found that quicker route before)

    if G.has_edge(start_node, end_node):

        if row['duration_hours'] < G[start_node][end_node]['duration_hours']:

            G[start_node][end_node].update(

                duration_hours=row['duration_hours'],

                distance_km=row['total_distance_km'],

                avg_sog=row['avg_sog'],

                mmsi=row['mmsi'],

            )

    else:

        G.add_edge(

            start_node, end_node,

            duration_hours=row['duration_hours'],

            distance_km=row['total_distance_km'],

            avg_sog=row['avg_sog'],

            mmsi=row['mmsi'],

        )



print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")



# Add reverse edges too - open ocean shipping lanes are generally sailable

# in both directions, even if AIS only recorded a ship traveling it once,

# one way. This fixes paths failing just because of recording direction.

reverse_edges = [(v, u, dict(data)) for u, v, data in G.edges(data=True) if not G.has_edge(v, u)]

for v, u, data in reverse_edges:

    G.add_edge(v, u, **data)

print(f"Added {len(reverse_edges)} reverse edges for bidirectional routing")

print(f"Graph now: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")



# Quick connectivity check - how many separate "islands" exist in the network

undirected_check = G.to_undirected()

n_components = nx.number_connected_components(undirected_check)

largest = max(nx.connected_components(undirected_check), key=len)

print(f"Connected pieces: {n_components}  |  Largest piece covers {len(largest)} nodes "

      f"({100 * len(largest) / G.number_of_nodes():.1f}% of the network)")





# ============================================================

# 2. Estimate fuel cost per edge using the Layer 1 model

#

# AIS segments don't have real weather or shaft power data, so three

# things are built here:

#   - Heading: computed for real from each edge's start/end coordinates

#   - Shaft power: estimated from the REAL speed-to-power relationship

#     in your training data (not guessed - learned from real data)

#   - Weather + sea floor depth: TYPICAL (average) conditions from your

#     training data, since real weather for these specific historical

#     voyages isn't available

#

# Result: an ESTIMATED fuel cost under assumed-average conditions.

# Label it that way in your report - it is not a measured value.

# ============================================================

MODEL_FOLDER = os.environ.get("VESSEL_MODEL_FOLDER", os.path.join(os.path.dirname(PROJECT_ROOT), "ML Model"))

TRAINING_DATA_FILE = os.path.join(DATA_FOLDER, "engine_propulsion_weather_dataset.csv")



MODEL_PATH = os.path.join(MODEL_FOLDER, "Vessel_Fuel_XGBoost.json")
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"XGBoost JSON model not found: {MODEL_PATH}")
rf_model = XGBRegressor()
rf_model.load_model(MODEL_PATH)
feature_order = list(rf_model.get_booster().feature_names or [])
if not feature_order:
    raise ValueError("JSON model has no feature names; cannot safely order prediction inputs")
print(f"XGBoost JSON model loaded successfully ({len(feature_order)} features)")



if not os.path.isfile(TRAINING_DATA_FILE):
    raise FileNotFoundError(f"Training dataset not found: {TRAINING_DATA_FILE}")
training_df = pd.read_csv(TRAINING_DATA_FILE)
required_training = {'Ship_SpeedThroughWater', 'Consumer_Total_ShaftPower',
    'Weather_WindSpeed10M', 'Weather_WindGusts10M', 'Weather_WindDirection10M',
    'Weather_WaveHeight', 'Weather_WaveDirection', 'Weather_SwellWaveHeight',
    'Weather_SwellWaveDirection', 'Weather_SwellWavePeakPeriod',
    'Weather_SwellWavePeriod', 'Weather_WavePeriod',
    'Weather_OceanCurrentVelocity', 'Weather_OceanCurrentDirection',
    'Environment_SeaFloorDepth'}
missing_training = required_training - set(training_df.columns)
if missing_training:
    raise ValueError(f"Training dataset missing columns: {sorted(missing_training)}")
for col in required_training:
    training_df[col] = pd.to_numeric(training_df[col], errors='coerce')
training_df = training_df.replace([np.inf, -np.inf], np.nan)
for col in required_training:
    if not training_df[col].notna().any():
        raise ValueError(f"Training column has no valid numeric values: {col}")

DESIGN_SPEED = 14.0  # keep in sync with step 4



# Typical (average) weather + depth conditions from the training data

TYPICAL_CONDITIONS = {

    'Weather_WindSpeed10M': training_df['Weather_WindSpeed10M'].mean() * 1.94384,  # m/s -> knots

    'Weather_WindGusts10M': training_df['Weather_WindGusts10M'].mean() * 1.94384,

    'Weather_WindDirection10M': training_df['Weather_WindDirection10M'].mean(),

    'Weather_WaveHeight': training_df['Weather_WaveHeight'].mean(),

    'Weather_WaveDirection': training_df['Weather_WaveDirection'].mean(),

    'Weather_SwellWaveHeight': training_df['Weather_SwellWaveHeight'].mean(),

    'Weather_SwellWaveDirection': training_df['Weather_SwellWaveDirection'].mean(),

    'Weather_SwellWavePeakPeriod': training_df['Weather_SwellWavePeakPeriod'].mean(),

    'Weather_SwellWavePeriod': training_df['Weather_SwellWavePeriod'].mean(),

    'Weather_WavePeriod': training_df['Weather_WavePeriod'].mean(),

    'Weather_OceanCurrentVelocity': training_df['Weather_OceanCurrentVelocity'].mean(),

    'Weather_OceanCurrentDirection': training_df['Weather_OceanCurrentDirection'].mean(),

    'Environment_SeaFloorDepth': training_df['Environment_SeaFloorDepth'].mean(),

}



# Empirical speed -> shaft power lookup, built from real training data

# (binned by whole-knot speed, then interpolated for any query speed)

_speed_training = training_df[['Ship_SpeedThroughWater', 'Consumer_Total_ShaftPower']].dropna()
_speed_training = _speed_training[(_speed_training['Ship_SpeedThroughWater'] > 0) & (_speed_training['Consumer_Total_ShaftPower'] >= 0)]
if _speed_training.empty:
    raise ValueError('No valid speed/shaft-power observations in training CSV')
_speed_power = _speed_training.groupby(_speed_training['Ship_SpeedThroughWater'].round())['Consumer_Total_ShaftPower'].mean().sort_index()

_speed_bins = _speed_power.index.values

_power_values = _speed_power.values



def estimate_shaft_power(speed_knots):

    speed_knots = float(speed_knots)
    if not np.isfinite(speed_knots) or speed_knots <= 0:
        speed_knots = float(np.median(_speed_bins))
    return float(np.interp(speed_knots, _speed_bins, _power_values))





def calculate_bearing(lat1, lon1, lat2, lon2):

    """Real compass bearing from point 1 to point 2 - not an assumption."""

    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    dlon = lon2 - lon1

    x = math.sin(dlon) * math.cos(lat2)

    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)

    return (math.degrees(math.atan2(x, y)) + 360) % 360





def engineer_features(d):

    """Same feature engineering used in training / the demo app."""

    wind_speed_knots = d['Weather_WindSpeed10M']  # already in knots here

    wind_gust_knots = d['Weather_WindGusts10M']



    stw = d['Ship_SpeedThroughWater']

    sog = d['Ship_SpeedOverGround']

    heading = d['Ship_Heading']



    speed_loss = DESIGN_SPEED - stw

    slip_ratio = 0 if stw == 0 else (stw - sog) / stw

    stw_squared = stw ** 2

    stw_cubed = stw ** 3

    stw_rolling_avg_6 = stw



    relative_wind_angle = (d['Weather_WindDirection10M'] - heading) % 360

    headwind_component = wind_speed_knots * math.cos(math.radians(relative_wind_angle))

    gust_factor = wind_gust_knots - wind_speed_knots



    relative_wave_angle = (d['Weather_WaveDirection'] - heading) % 360

    head_wave_component = d['Weather_WaveHeight'] * math.cos(math.radians(relative_wave_angle))



    relative_swell_angle = (d['Weather_SwellWaveDirection'] - heading) % 360

    head_swell_component = d['Weather_SwellWaveHeight'] * math.cos(math.radians(relative_swell_angle))



    relative_current_angle = (d['Weather_OceanCurrentDirection'] - heading) % 360

    current_along_heading = d['Weather_OceanCurrentVelocity'] * math.cos(math.radians(relative_current_angle))



    bins = [0, 1, 3, 6, 10, 16, 21, 27, 33, 40, 47, 55, 63, np.inf]

    beaufort = int(np.searchsorted(bins, max(0.0, wind_speed_knots), side="right") - 1)
    beaufort = min(beaufort, len(bins) - 2)



    sea_state_index = d['Weather_WaveHeight'] * 0.7 + d['Weather_SwellWaveHeight'] * 0.3

    power_speed_ratio = 0 if stw == 0 else d['Consumer_Total_ShaftPower'] / stw

    is_shallow_water = int(d['Environment_SeaFloorDepth'] < 30)

    speed_x_wave = stw * d['Weather_WaveHeight']

    speed_x_headwind = stw * headwind_component



    return {

        **d,

        'speed_loss': speed_loss, 'slip_ratio': slip_ratio,

        'stw_squared': stw_squared, 'stw_cubed': stw_cubed, 'stw_rolling_avg_6': stw_rolling_avg_6,

        'relative_wind_angle': relative_wind_angle, 'headwind_component': headwind_component, 'gust_factor': gust_factor,

        'relative_wave_angle': relative_wave_angle, 'head_wave_component': head_wave_component,

        'relative_swell_angle': relative_swell_angle, 'head_swell_component': head_swell_component,

        'relative_current_angle': relative_current_angle, 'current_along_heading': current_along_heading,

        'beaufort': beaufort, 'sea_state_index': sea_state_index, 'power_speed_ratio': power_speed_ratio,

        'is_shallow_water': is_shallow_water, 'speed_x_wave': speed_x_wave, 'speed_x_headwind': speed_x_headwind,

    }





def build_edge_features(lat1, lon1, lat2, lon2, speed_knots):

    """Build the engineered feature row for one edge - NO model call here,

    that happens once for all edges together (see batch step below)."""

    heading = calculate_bearing(lat1, lon1, lat2, lon2)

    shaft_power = estimate_shaft_power(speed_knots)



    raw_row = {

        'Consumer_Total_ShaftPower': shaft_power,

        # Port = Total is a data-grounded simplification: your training data

        # showed single-engine operation (Port == Total, Starboard missing)

        # in a large share of rows, so this matches a common real pattern

        'Propeller_Port_ShaftPower': shaft_power,

        'Propeller_Total_ShaftPower': shaft_power,

        'Ship_Bearing': heading,

        'Ship_Heading': heading,

        'Ship_SpeedOverGround': speed_knots,

        'Ship_SpeedThroughWater': speed_knots,

        **TYPICAL_CONDITIONS,

    }

    return engineer_features(raw_row)





print("\nBuilding features for all edges...")

edge_list = list(G.edges(data=True))  # fixed order so results line up later

feature_rows = []

for u, v, data in edge_list:

    lat1, lon1 = G.nodes[u]['lat'], G.nodes[u]['lon']

    lat2, lon2 = G.nodes[v]['lat'], G.nodes[v]['lon']

    speed = data.get('avg_sog', 10.0)
    if pd.isna(speed) or not np.isfinite(speed) or speed <= 0:
        speed = 10.0

    feature_rows.append(build_edge_features(lat1, lon1, lat2, lon2, speed))



print(f"Running ONE batched prediction for all {len(feature_rows)} edges...")

all_features = pd.DataFrame(feature_rows)
missing_features = [col for col in feature_order if col not in all_features.columns]
if missing_features:
    raise ValueError(f"Model features missing from engineering: {missing_features}")
X_all_edges = all_features.loc[:, feature_order].replace([np.inf, -np.inf], np.nan)
if X_all_edges.isna().any().any():
    bad_cols = X_all_edges.columns[X_all_edges.isna().any()].tolist()
    raise ValueError(f"Non-finite values in engineered model inputs: {bad_cols}")

fuel_rates = np.asarray(rf_model.predict(X_all_edges), dtype=float)
if not np.isfinite(fuel_rates).all():
    raise ValueError('XGBoost produced NaN or infinite fuel predictions')
negative_count = int(np.sum(fuel_rates < 0))
if negative_count:
    print(f"Warning: clipped {negative_count} negative fuel predictions to zero")
fuel_rates = np.maximum(fuel_rates, 0.0)  # Dijkstra requires nonnegative weights



print("Assigning fuel costs back to the graph...")

for (u, v, data), fuel_rate in zip(edge_list, fuel_rates):

    data['fuel_cost_estimated'] = fuel_rate * data['duration_hours']



print("Fuel cost estimation done - every edge now has 'fuel_cost_estimated'.")
print("NOTE: Fuel units and engineering assumptions must be validated against the training pipeline.")





# ============================================================

# 3. Dijkstra - lowest total cost between two nodes

# (pass weight='duration_hours', 'distance_km', or 'fuel_cost_estimated')

# ============================================================

def find_path_dijkstra(graph, start_node, end_node, weight='duration_hours'):

    try:

        path = nx.dijkstra_path(graph, start_node, end_node, weight=weight)

        total_cost = nx.dijkstra_path_length(graph, start_node, end_node, weight=weight)

        return path, total_cost

    except (nx.NetworkXNoPath, nx.NodeNotFound):

        return None, None





# ============================================================

# 4. A* - same result as Dijkstra here, but usually faster because

# the heuristic guides the search toward the goal instead of

# exploring in every direction equally

# ============================================================

def time_heuristic(node_a, node_b, graph, assumed_speed_knots=12.0):

    """Straight-line time estimate between two nodes, used to guide A*."""

    lat1, lon1 = graph.nodes[node_a]['lat'], graph.nodes[node_a]['lon']

    lat2, lon2 = graph.nodes[node_b]['lat'], graph.nodes[node_b]['lon']

    dist_km = haversine_km(lat1, lon1, lat2, lon2)

    speed_kmh = assumed_speed_knots * 1.852

    return dist_km / speed_kmh  # hours





def find_path_astar(graph, start_node, end_node, weight='duration_hours'):

    try:

        # Zero is admissible for every nonnegative edge-cost metric.
        # The old 12-knot time heuristic could overestimate and return suboptimal routes.
        heuristic = lambda a, b: 0.0

        path = nx.astar_path(graph, start_node, end_node, heuristic=heuristic, weight=weight)

        total_cost = nx.astar_path_length(graph, start_node, end_node, heuristic=heuristic, weight=weight)

        return path, total_cost

    except (nx.NetworkXNoPath, nx.NodeNotFound):

        return None, None





# ============================================================

# EXAMPLE: pick two real nodes from the graph and find a path.

# Replace these with real coordinates you care about once this works.

# ============================================================

if __name__ == "__main__":

    nodes_list = list(G.nodes)

    start_example = nodes_list[0]

    end_example = nodes_list[min(50, len(nodes_list) - 1)]



    print(f"\nExample: finding path from {start_example} to {end_example}")



    path, cost = find_path_dijkstra(G, start_example, end_example, weight='duration_hours')

    if path:

        print(f"Dijkstra (fastest) found a path with {len(path)} stops, total time: {cost:.2f} hours")

        print("Path:", " -> ".join(path))

    else:

        print("No path found between these two example nodes (try a different pair - "

              "the network may have separate pieces, see the connectivity check above)")



    path_fuel, cost_fuel = find_path_dijkstra(G, start_example, end_example, weight='fuel_cost_estimated')

    if path_fuel:

        print(f"\nDijkstra (lowest estimated fuel) found a path with {len(path_fuel)} stops, "

              f"total estimated fuel: {cost_fuel:.4f} metric tons")

        print("Path:", " -> ".join(path_fuel))



    path_astar, cost_astar = find_path_astar(G, start_example, end_example, weight='duration_hours')

    if path_astar:

        print(f"\nA* (fastest) found a path with {len(path_astar)} stops, total time: {cost_astar:.2f} hours")



    # ============================================================

    # Test several random pairs (within the largest connected piece)

    # to see if fastest and lowest-fuel routes ever actually differ

    # ============================================================

    import random

    random.seed(42)

    largest_list = list(largest)

    n_tests = 15

    n_diverged = 0



    print(f"\n--- Testing {n_tests} random pairs for fastest vs lowest-fuel divergence ---")

    for _ in range(n_tests):

        a, b = random.sample(largest_list, 2)

        p_time, _ = find_path_dijkstra(G, a, b, weight='duration_hours')

        p_fuel, _ = find_path_dijkstra(G, a, b, weight='fuel_cost_estimated')

        if p_time and p_fuel:

            same = p_time == p_fuel

            if not same:

                n_diverged += 1

            print(f"{a} -> {b}: {'SAME route' if same else 'DIFFERENT routes'}")



    print(f"\n{n_diverged} out of {n_tests} pairs had different fastest vs lowest-fuel routes.")