"""
Step 2: turn hub coordinates into real place names, merging nodes
that resolve to the same place (e.g. the 4 separate LA/Long Beach
nodes become one "Los Angeles, US" entry, keeping whichever node
has the most connections).

Run this in the SAME folder as route_graph.py.
"""

import reverse_geocoder as rg
from route_graph import G

N_HUBS = 30

node_degree = dict(G.degree())
top_hubs = sorted(node_degree, key=node_degree.get, reverse=True)[:N_HUBS]

# ============================================================
# Reverse geocode all candidates (offline - no internet/API key)
# ============================================================
hub_coords = [(G.nodes[n]['lat'], G.nodes[n]['lon']) for n in top_hubs]
# mode=1 = single-process - avoids a Windows multiprocessing bug, and
# we only have 30 points anyway so parallelism wouldn't help here
geocode_results = rg.search(hub_coords, mode=1)

# ============================================================
# Merge duplicates: group by place name, keep the highest-connection
# node as the representative for each unique place
# ============================================================
place_to_best_node = {}  # place name -> (node_id, degree)

for node_id, result in zip(top_hubs, geocode_results):
    place_name = f"{result['name']}, {result['cc']}"
    degree = node_degree[node_id]

    if place_name not in place_to_best_node or degree > place_to_best_node[place_name][1]:
        place_to_best_node[place_name] = (node_id, degree)

# Final clean hub list: place name -> node_id
hub_names = {node_id: name for name, (node_id, degree) in place_to_best_node.items()}

print(f"Merged {N_HUBS} candidate nodes down to {len(hub_names)} distinct places:\n")
for name, (node_id, degree) in sorted(place_to_best_node.items(), key=lambda x: -x[1][1]):
    print(f"  {name}  -  {degree} connections  [{node_id}]")