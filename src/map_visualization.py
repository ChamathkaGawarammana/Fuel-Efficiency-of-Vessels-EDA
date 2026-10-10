"""
Final step: visualize the route network on a world map.
Each segment is colored green (low cost) / yellow (medium) / red (high),
plus one example optimized route is highlighted on top.

Run this in the SAME folder as route_graph.py - it reuses the graph,
model, and path-finding already built there.
"""

import random
import numpy as np
import folium
import networkx as nx
from route_graph import G, find_path_dijkstra  # reuses everything already built

OUTPUT_HTML = "shipping_routes_map.html"

# Switch between 'duration_hours' (time) and 'fuel_cost_estimated' (fuel)
WEIGHT_TO_VISUALIZE = 'duration_hours'

# Full network can be slow to render in a browser - cap it for performance.
# Raise this if your browser handles it fine, lower it if it's laggy.
MAX_EDGES_TO_DRAW = 4000


# ============================================================
# 1. Collect UNIQUE segments - the graph has both directions of
# each route (A->B and B->A), but they're the same line visually,
# so only draw one of each
# ============================================================
seen_pairs = set()
unique_edges = []
for u, v, data in G.edges(data=True):
    pair_key = tuple(sorted([u, v]))
    if pair_key not in seen_pairs:
        seen_pairs.add(pair_key)
        unique_edges.append((u, v, data))

print(f"{len(unique_edges)} unique segments available to draw")

if len(unique_edges) > MAX_EDGES_TO_DRAW:
    random.seed(42)
    unique_edges = random.sample(unique_edges, MAX_EDGES_TO_DRAW)
    print(f"Sampled down to {MAX_EDGES_TO_DRAW} for rendering performance")


# ============================================================
# 2. Color scale: green (cheapest third) -> yellow (middle third)
# -> red (most expensive third), based on this network's own data
# ============================================================
costs = [data[WEIGHT_TO_VISUALIZE] for _, _, data in unique_edges]
low_cutoff = np.percentile(costs, 33)
high_cutoff = np.percentile(costs, 67)

def cost_to_color(cost):
    if cost < low_cutoff:
        return '#2ecc71'  # green
    elif cost < high_cutoff:
        return '#f1c40f'  # yellow
    else:
        return '#e74c3c'  # red


# ============================================================
# 3. Build the map, centered on the average position of all points
# ============================================================
all_lats = [G.nodes[u]['lat'] for u, v, d in unique_edges] + [G.nodes[v]['lat'] for u, v, d in unique_edges]
all_lons = [G.nodes[u]['lon'] for u, v, d in unique_edges] + [G.nodes[v]['lon'] for u, v, d in unique_edges]
center_lat = sum(all_lats) / len(all_lats)
center_lon = sum(all_lons) / len(all_lons)

# Esri's free Ocean basemap - no API key needed, and shows real ocean
# depth/bathymetry, which fits a shipping-route map well
m = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles=None)
folium.TileLayer(
    tiles='https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}',
    attr='Esri, GEBCO, NOAA, National Geographic, DeLorme, HERE, Geonames.org, and other contributors',
    name='Esri Ocean Basemap',
).add_to(m)

# Fallback option if you'd rather have a plain, guaranteed-free map instead:
# m = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles='OpenStreetMap')

import searoute as sr

_fallback_count = 0
_fallback_errors_seen = {}  # error message -> count, so we can see patterns

def get_sea_path(lat1, lon1, lat2, lon2):
    """Realistic sea-following path between two points, avoiding land.
    Falls back to a straight line if searoute can't find a route (e.g.
    a point too close to shore, or an inland lake it doesn't cover)."""
    global _fallback_count
    try:
        route = sr.searoute([lon1, lat1], [lon2, lat2])  # searoute uses [lon, lat]
        coords = route['geometry']['coordinates']
        return [[lat, lon] for lon, lat in coords]
    except Exception as e:
        _fallback_count += 1
        err_msg = str(e)[:80]
        _fallback_errors_seen[err_msg] = _fallback_errors_seen.get(err_msg, 0) + 1
        return [[lat1, lon1], [lat2, lon2]]


print("Computing sea-following paths (this replaces straight lines that could cross land)...")
for i, (u, v, data) in enumerate(unique_edges):
    lat1, lon1 = G.nodes[u]['lat'], G.nodes[u]['lon']
    lat2, lon2 = G.nodes[v]['lat'], G.nodes[v]['lon']
    color = cost_to_color(data[WEIGHT_TO_VISUALIZE])
    sea_path = get_sea_path(lat1, lon1, lat2, lon2)
    if (i + 1) % 500 == 0:
        print(f"  {i + 1}/{len(unique_edges)} routes computed...")
    folium.PolyLine(
        locations=sea_path,
        color=color,
        weight=2,
        opacity=0.6,
        tooltip=f"{WEIGHT_TO_VISUALIZE}: {data[WEIGHT_TO_VISUALIZE]:.2f}",
    ).add_to(m)

print(f"\n{_fallback_count}/{len(unique_edges)} edges fell back to a straight line.")
if _fallback_errors_seen:
    print("Error messages seen (and how often):")
    for err, count in sorted(_fallback_errors_seen.items(), key=lambda x: -x[1]):
        print(f"  [{count}x] {err}")


# ============================================================
# 4. Highlight ONE example optimized route on top, so the map shows
# both the overall cost pattern AND a concrete "best path" result
# ============================================================
undirected_check = G.to_undirected()
largest = max(nx.connected_components(undirected_check), key=len)
largest_list = list(largest)

random.seed(1)
example_start, example_end = random.sample(largest_list, 2)
best_path, best_cost = find_path_dijkstra(G, example_start, example_end, weight=WEIGHT_TO_VISUALIZE)

if best_path:
    # Build the sea-following path hop by hop, since the example route
    # is itself a chain of individual edges through the graph
    path_coords = []
    for i in range(len(best_path) - 1):
        lat1, lon1 = G.nodes[best_path[i]]['lat'], G.nodes[best_path[i]]['lon']
        lat2, lon2 = G.nodes[best_path[i + 1]]['lat'], G.nodes[best_path[i + 1]]['lon']
        path_coords.extend(get_sea_path(lat1, lon1, lat2, lon2))
    folium.PolyLine(
        locations=path_coords,
        color='#3498db',  # bright blue - stands out from the green/yellow/red network
        weight=5,
        opacity=0.95,
        tooltip=f"Example optimized route - total {WEIGHT_TO_VISUALIZE}: {best_cost:.2f}",
    ).add_to(m)
    for coord in [path_coords[0], path_coords[-1]]:
        folium.CircleMarker(location=coord, radius=6, color='#3498db', fill=True, fill_opacity=1).add_to(m)
    print(f"Highlighted example route: {example_start} -> {example_end}, cost: {best_cost:.2f}")
else:
    print(f"Could not find an example path between {example_start} and {example_end} - map still saved without it")


# ============================================================
# 5. Legend
# ============================================================
legend_html = """
<div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
            background-color: white; padding: 12px 16px; border-radius: 8px;
            font-family: sans-serif; font-size: 14px; box-shadow: 0 2px 8px rgba(0,0,0,0.3);">
<b>Route cost</b><br>
<span style="color:#2ecc71;">&#9679;</span> Low<br>
<span style="color:#f1c40f;">&#9679;</span> Medium<br>
<span style="color:#e74c3c;">&#9679;</span> High<br>
<span style="color:#3498db;">&#9679;</span> Example optimized route
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))

m.save(OUTPUT_HTML)
print(f"\nMap saved to {OUTPUT_HTML} - open this file in your browser to view it")