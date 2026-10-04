"""
Step 1: find the most-connected hub nodes in your route network.
These represent the real, frequently-used shipping hubs in your data -
good candidates for the dropdown in the final app.

Run this in the SAME folder as route_graph.py.
"""

from route_graph import G

N_HUBS = 30

# How many edges (in + out) touch each node - more connections means
# that point shows up as a start or end across many real voyages
node_degree = dict(G.degree())

# Sort nodes by connection count, take the top N
top_hubs = sorted(node_degree, key=node_degree.get, reverse=True)[:N_HUBS]

print(f"\nTop {N_HUBS} hub nodes by connection count:")
for node_id in top_hubs:
    lat, lon = G.nodes[node_id]['lat'], G.nodes[node_id]['lon']
    print(f"  {node_id}  (lat={lat:.2f}, lon={lon:.2f})  -  {node_degree[node_id]} connections")