"""Audit a route stored in precomputed_network.pkl; run from its folder."""
from pathlib import Path
import pickle
import math
import csv
import networkx as nx

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'precomputed_network.pkl'
START = 'Long Beach, US'
END = 'San Francisco, US'
WEATHER = 'rough'


def haversine_km(a, b):
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    q = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 6371.0088 * 2 * math.asin(min(1, math.sqrt(q)))

with SOURCE.open('rb') as f:
    data = pickle.load(f)  # Only load trusted pickle files.
G = data['graph']
names = data['hub_names']
name_to_id = {v: k for k, v in names.items()}
start, end = name_to_id[START], name_to_id[END]
weight = f'fuel_cost_{WEATHER}'

routes = {
    'fastest': nx.shortest_path(G, start, end, weight='duration_hours'),
    'lowest_fuel': nx.shortest_path(G, start, end, weight=weight),
}
rows = []
for kind, path in routes.items():
    print(f'\n{kind.upper()} ({len(path)} nodes)')
    for idx, (u, v) in enumerate(zip(path, path[1:]), start=1):
        edge = G[u][v]
        p = (float(G.nodes[u]['lat']), float(G.nodes[u]['lon']))
        q = (float(G.nodes[v]['lat']), float(G.nodes[v]['lon']))
        distance = float(edge['distance_km'])
        hours = float(edge['duration_hours'])
        straight = haversine_km(p, q)
        speed = distance / hours / 1.852 if hours > 0 else math.inf
        flags = []
        if hours <= 0 or distance <= 0:
            flags.append('INVALID_DISTANCE_OR_TIME')
        if speed > 25:
            flags.append('HIGH_IMPLIED_SPEED_REVIEW_VESSEL_TYPE')
        if straight > 100:
            flags.append('LONG_UNVERIFIED_STRAIGHT_CONNECTION')
        if distance + 1e-6 < straight:
            flags.append('RECORDED_DISTANCE_SHORTER_THAN_GEODESIC')
        rows.append(dict(route=kind, edge_number=idx, start_node=u, end_node=v,
                         start_lat=p[0], start_lon=p[1], end_lat=q[0], end_lon=q[1],
                         recorded_distance_km=round(distance, 2),
                         straight_line_km=round(straight, 2),
                         duration_hours=round(hours, 3),
                         implied_speed_knots=round(speed, 2),
                         recorded_avg_sog=edge.get('avg_sog'),
                         estimated_fuel=edge.get(weight),
                         flags='; '.join(flags)))
        print(f'  Edge {idx}: {distance:.1f} km, {hours:.2f} h, '
              f'{speed:.1f} kn; geodesic {straight:.1f} km; {flags or "no automatic flags"}')
    total_km = sum(float(G[u][v]['distance_km']) for u, v in zip(path, path[1:]))
    total_h = sum(float(G[u][v]['duration_hours']) for u, v in zip(path, path[1:]))
    total_f = sum(float(G[u][v][weight]) for u, v in zip(path, path[1:]))
    print(f'TOTAL: {total_km:.2f} km, {total_h:.2f} hours, fuel estimate {total_f:.3f} (verify units)')

out = BASE / 'route_geometry_audit.csv'
with out.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'\nSaved {out}')
print('Flags identify items to investigate; they do not prove land crossings.')
