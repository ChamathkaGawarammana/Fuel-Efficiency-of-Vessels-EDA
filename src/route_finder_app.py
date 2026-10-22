"""
Step 5-6: Route Optimizer - pick a departure port, a destination port,
and sea conditions (Calm/Typical/Rough), get the top 3 lowest
estimated-fuel routes, and view them on a focused map.

Run with: streamlit run route_finder_app.py
Must be in the same folder as precomputed_network.pkl
(the output of precompute_network.py)
"""

import pickle
import streamlit as st
import networkx as nx
import folium
from streamlit_folium import st_folium
import searoute as sr

st.set_page_config(page_title="Vessel Route Optimizer", layout="wide")

N_ROUTES = 3
ROUTE_COLORS = ['#2ecc71', '#f1c40f', '#e74c3c']  # green=1st, yellow=2nd, red=3rd


# ============================================================
# Load the precomputed network (cached - only loads once per session)
# ============================================================
@st.cache_resource
def load_network():
    with open("precomputed_network.pkl", "rb") as f:
        data = pickle.load(f)
    return data['graph'], data['hub_nodes'], data['hub_names']

G, hub_nodes, hub_names = load_network()

name_to_node = {name: node_id for node_id, name in hub_names.items()}
place_options = sorted(name_to_node.keys())


def get_sea_path(lat1, lon1, lat2, lon2):
    """Sea-following path between two points, avoiding land. Falls back
    to a straight line if searoute can't find a route for this pair."""
    try:
        route = sr.searoute([lon1, lat1], [lon2, lat2])  # searoute uses [lon, lat]
        coords = route['geometry']['coordinates']
        return [[lat, lon] for lon, lat in coords]
    except Exception:
        return [[lat1, lon1], [lat2, lon2]]


def build_route_map(routes):
    """Map focused on just these routes - not the whole world."""
    all_coords = []
    route_line_coords = []  # per-route list of drawn points, for bounds + drawing

    for route in routes:
        path = route['path']
        line_coords = []
        for j in range(len(path) - 1):
            lat1, lon1 = G.nodes[path[j]]['lat'], G.nodes[path[j]]['lon']
            lat2, lon2 = G.nodes[path[j + 1]]['lat'], G.nodes[path[j + 1]]['lon']
            line_coords.extend(get_sea_path(lat1, lon1, lat2, lon2))
        route_line_coords.append(line_coords)
        all_coords.extend(line_coords)

    center_lat = sum(c[0] for c in all_coords) / len(all_coords)
    center_lon = sum(c[1] for c in all_coords) / len(all_coords)

    m = folium.Map(location=[center_lat, center_lon], tiles=None)
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}',
        attr='Esri, GEBCO, NOAA, National Geographic, DeLorme, HERE, Geonames.org, and other contributors',
        name='Esri Ocean Basemap',
    ).add_to(m)

    for i, (route, line_coords) in enumerate(zip(routes, route_line_coords)):
        color = ROUTE_COLORS[i] if i < len(ROUTE_COLORS) else '#3498db'
        folium.PolyLine(
            locations=line_coords,
            color=color,
            weight=5 if i == 0 else 3,
            opacity=0.9 if i == 0 else 0.6,
            tooltip=f"Route {i + 1}: {route['fuel']:.2f} MT, {route['time']:.1f} hrs",
        ).add_to(m)

    start_path = routes[0]['path']
    start_lat, start_lon = G.nodes[start_path[0]]['lat'], G.nodes[start_path[0]]['lon']
    end_lat, end_lon = G.nodes[start_path[-1]]['lat'], G.nodes[start_path[-1]]['lon']
    folium.Marker([start_lat, start_lon], tooltip="Departure", icon=folium.Icon(color='green')).add_to(m)
    folium.Marker([end_lat, end_lon], tooltip="Destination", icon=folium.Icon(color='red')).add_to(m)

    # Focus the map on just these routes, not the whole world
    lats = [c[0] for c in all_coords]
    lons = [c[1] for c in all_coords]
    m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])

    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
                background-color: white; padding: 10px 14px; border-radius: 8px;
                font-family: sans-serif; font-size: 13px; color: #222;
                box-shadow: 0 2px 8px rgba(0,0,0,0.3);">
    <b style="color:#222;">Routes</b><br>
    <span style="color:#2ecc71;">&#9679;</span> <span style="color:#222;">Route 1 (lowest cost)</span><br>
    <span style="color:#f1c40f;">&#9679;</span> <span style="color:#222;">Route 2</span><br>
    <span style="color:#e74c3c;">&#9679;</span> <span style="color:#222;">Route 3</span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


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
        st.session_state.pop('routes', None)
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

        # Store in session_state so the "Show on map" button (a separate
        # click, triggering its own rerun) can still see these routes
        st.session_state['routes'] = routes
        st.session_state['route_summary'] = (departure, destination, scenario)

# ============================================================
# Show results + map, using whatever was last found (persists across
# reruns via session_state, e.g. when the map button is clicked)
# ============================================================
routes = st.session_state.get('routes')
if routes is not None:
    if not routes:
        dep, dest, scen = st.session_state['route_summary']
        st.warning(
            f"No route found between {dep} and {dest} in this network. "
            "These two ports may be in disconnected parts of the AIS data we have."
        )
    else:
        dep, dest, scen = st.session_state['route_summary']
        st.success(f"Found {len(routes)} route option(s) under {scen} conditions:")

        for i, route in enumerate(routes, 1):
            label = f"Route {i}" + (" — lowest cost" if i == 1 else "")
            st.subheader(label)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Est. fuel", f"{route['fuel']:.2f} MT")
            c2.metric("Time", f"{route['time']:.1f} hrs")
            c3.metric("Distance", f"{route['distance']:.0f} km")
            c4.metric("Stops", route['stops'])

            stop_labels = [hub_names.get(n, n) for n in route['path']]
            st.caption(" → ".join(stop_labels))
            st.divider()

        if st.button("Show on map"):
            with st.spinner("Drawing sea-following paths for each route..."):
                route_map = build_route_map(routes)
            st_folium(route_map, width=None, height=550, returned_objects=[])