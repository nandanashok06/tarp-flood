"""Join streets that touch -> data/processed/edges.parquet"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
from schema import check

MIN_SHARED_M = 1.0   # shared side needed
END_GAP_M = 1.0      # ends this close also count
SNAP_M = 0.1         # allows tiny drawing errors

seg = pd.read_parquet("data/processed/segments.parquet")
g = gpd.read_file(next(Path("data/raw").rglob("*.shp"))).reset_index(drop=True)
ids = seg.seg_id.to_numpy()
geom = g.geometry.iloc[ids].reset_index(drop=True)
print("invalid shapes repaired:", int((~geom.is_valid).sum()))
geom = geom.make_valid()

def ends_and_width(shape):
    p = np.array(shape.minimum_rotated_rectangle.exterior.coords)[:4]
    sides = [(np.linalg.norm(p[i] - p[(i + 1) % 4]), (p[i] + p[(i + 1) % 4]) / 2) for i in range(4)]
    sides.sort(key=lambda s: s[0])
    return [Point(sides[0][1]), Point(sides[1][1])], sides[0][0]

info = [ends_and_width(s) for s in geom]
ends = [i[0] for i in info]
print("short side of each shape (m):")
print(pd.Series([i[1] for i in info]).describe())

# pairs close enough to check
reach = max(END_GAP_M, 2.0) + 8
a, b = geom.sindex.query(geom.buffer(reach), predicate="intersects")
pairs = [(i, j) for i, j in zip(a, b) if i < j]
print("pairs to check:", len(pairs))

shared, gap = [], []
grown = geom.buffer(SNAP_M)
boundary = geom.boundary
for i, j in pairs:
    shared.append(boundary.iat[i].intersection(grown.iat[j]).length)
    gap.append(min(p.distance(q) for p in ends[i] for q in ends[j]))
shared, gap = np.array(shared), np.array(gap)

def build(end_gap):
    keep = (shared >= MIN_SHARED_M) | (gap <= end_gap)
    G = nx.Graph()
    G.add_nodes_from(range(len(ids)))
    G.add_edges_from(p for p, k in zip(pairs, keep) if k)
    return G, max(nx.connected_components(G), key=len)

print("\nHow much the end-gap choice matters:")
for t in [0.5, 1.0, 2.0]:
    G, big = build(t)
    print(f"  gap {t} m: links {G.number_of_edges()}, largest part {len(big) / len(ids):.2%}")

G, big = build(END_GAP_M)
parts = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
degree = pd.Series([d for _, d in G.degree()])
print("\nlargest part:", len(big), "of", len(ids), f"({len(big) / len(ids):.2%})")
print("number of parts:", len(parts), "| biggest five:", parts[:5])
print("streets with no links:", int((degree == 0).sum()))
print("links per street:")
print(degree.value_counts().sort_index().to_string())

edges = pd.DataFrame([(ids[i], ids[j]) for i, j in G.edges() if i in big], columns=["u", "v"])
check(edges, "edges").to_parquet("data/processed/edges.parquet", index=False)
print("saved edges", edges.shape)

inside = np.array([i in big for i in range(len(ids))])
fig, ax = plt.subplots(figsize=(14, 14))
gpd.GeoSeries(geom[inside]).plot(ax=ax, color="grey", edgecolor="grey")
if (~inside).any():
    gpd.GeoSeries(geom[~inside]).plot(ax=ax, color="red", edgecolor="red")
ax.set_aspect("equal")
ax.set_title("grey = connected, red = cut off")
fig.savefig("data/processed/graph_map.png", dpi=250)
print("saved data/processed/graph_map.png")
