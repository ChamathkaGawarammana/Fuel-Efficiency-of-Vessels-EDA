"""
Step 5: Route Optimizer - pick a departure port, a destination port,
and sea conditions (Calm/Typical/Rough), and get the top 3 lowest
estimated-fuel routes between them.

Run with: streamlit run route_finder_app.py
Must be in the same folder as precomputed_network.pkl
(the output of precompute_network.py)
"""

import pickle
import streamlit as st
import networkx as nx

st.set_page_config(page_title="Vessel Route Optimizer", layout="wide")

N_ROUTES = 3


# ============================================================
# Load the precomputed network (cached - only loads once per session)
# ============================================================
@st.cache_resource
def load_network():
    with open("precomputed_network.pkl", "rb") as f:
        data = pickle.load(f)
    return data['graph'], data['hub_nodes'], data['hub_names']

G, hub_nodes, hub_names = load_network()

# Reverse lookup: place name -> node id, for turning dropdown picks back
# into graph nodes
name_to_node = {name: node_id for node_id, name in hub_names.items()}
place_options = sorted(name_to_node.keys())


# ============================================================
# UI
# ============================================================
st.title("Vessel Route Optimizer")
st.write("Pick a departure port, a destination port, and sea conditions - get the lowest-cost routes.")

col1, col2, col3 = st.columns(3)
with col1:
    departure = st.selectbox("Departure", place_options, index=0)
with col2:
    default_dest_index = 1 if len(place_options) > 1 else 0
    destination = st.selectbox("Destination", place_options, index=default_dest_index)
with col3:
    scenario = st.selectbox("Sea conditions", ["Calm", "Typical", "Rough"], index=1)

if st.button("Find routes", type="primary"):
    if departure == destination:
        st.error("Departure and destination must be different places.")
    else:
        start_node = name_to_node[departure]
        end_node = name_to_node[destination]
        weight_key = f"fuel_cost_{scenario.lower()}"

        with st.spinner(f"Searching for the {N_ROUTES} lowest-cost routes under {scenario} conditions..."):
            routes = []
            try:
                path_generator = nx.shortest_simple_paths(G, start_node, end_node, weight=weight_key)
                for i, path in enumerate(path_generator):
                    if i >= N_ROUTES:
                        break
                    total_fuel = sum(G[path[j]][path[j + 1]][weight_key] for j in range(len(path) - 1))
                    total_time = sum(G[path[j]][path[j + 1]]['duration_hours'] for j in range(len(path) - 1))
                    total_distance = sum(G[path[j]][path[j + 1]]['distance_km'] for j in range(len(path) - 1))
                    routes.append({
                        'path': path,
                        'fuel': total_fuel,
                        'time': total_time,
                        'distance': total_distance,
                        'stops': len(path),
                    })
            except nx.NetworkXNoPath:
                routes = []
            except nx.NodeNotFound:
                st.error("One of the selected ports isn't in the route network.")
                routes = None

        if routes is not None:
            if not routes:
                st.warning(
                    f"No route found between {departure} and {destination} in this network. "
                    "These two ports may be in disconnected parts of the AIS data we have."
                )
            else:
                st.success(f"Found {len(routes)} route option(s) under {scenario} conditions:")

                for i, route in enumerate(routes, 1):
                    label = f"Route {i}" + (" — lowest cost" if i == 1 else "")
                    st.subheader(label)

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Est. fuel", f"{route['fuel']:.2f} MT")
                    c2.metric("Time", f"{route['time']:.1f} hrs")
                    c3.metric("Distance", f"{route['distance']:.0f} km")
                    c4.metric("Stops", route['stops'])

                    # Named hubs show their place name; other waypoints
                    # (not one of the 26 hubs) show as raw coordinates -
                    # that's honest, since we only have real names for hubs
                    stop_labels = [hub_names.get(n, n) for n in route['path']]
                    st.caption(" → ".join(stop_labels))
                    st.divider()