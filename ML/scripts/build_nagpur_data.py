"""Build Nagpur road network data, places.json, and precomputed travel matrices.

Preferred path (online): downloads drivable road graph around Sitabuldi, Nagpur
via OSMnx, keeps the largest strongly connected component, snaps hubs, chargers,
and sampled customer points to nearest nodes, and precomputes shortest-path
distance (km) and travel time (min) matrices via Dijkstra.

Offline fallback: if OSMnx is unavailable or download fails (or --offline is
passed), builds symmetric matrices using haversine * 1.35 circuity and 22 km/h
mean urban speed with small seeded noise, and records geo_mode="fallback".
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HUBS: List[Dict[str, Any]] = [
    {"id": "H1", "name": "Sitabuldi Hub", "lat": 21.1458, "lon": 79.0882},
    {"id": "H2", "name": "MIHAN Hub", "lat": 21.0700, "lon": 79.0250},
    {"id": "H3", "name": "Kamptee Road Hub", "lat": 21.1800, "lon": 79.1250},
]

CUSTOMER_AREAS: List[Dict[str, Any]] = [
    {"name": "Dharampeth", "lat": 21.1350, "lon": 79.0660},
    {"name": "Sadar", "lat": 21.1600, "lon": 79.0830},
    {"name": "Itwari", "lat": 21.1450, "lon": 79.1120},
    {"name": "Manish Nagar", "lat": 21.0950, "lon": 79.0650},
    {"name": "Wardhaman Nagar", "lat": 21.1250, "lon": 79.1250},
    {"name": "Hingna Road", "lat": 21.1090, "lon": 78.9890},
    {"name": "Trimurti Nagar", "lat": 21.1200, "lon": 79.0600},
    {"name": "Ramdaspeth", "lat": 21.1380, "lon": 79.0750},
    {"name": "Pratap Nagar", "lat": 21.1180, "lon": 79.0550},
    {"name": "Kalamna", "lat": 21.1700, "lon": 79.1300},
    {"name": "Besa", "lat": 21.0700, "lon": 79.1000},
    {"name": "Bajaj Nagar", "lat": 21.1330, "lon": 79.0600},
]

CHARGERS: List[Dict[str, Any]] = [
    {
        "id": "C1",
        "name": "Sitabuldi",
        "lat": 21.1470,
        "lon": 79.0870,
        "plugs": [{"type": "DC", "power_kw": 30.0}, {"type": "DC", "power_kw": 30.0}],
    },
    {
        "id": "C2",
        "name": "Dharampeth",
        "lat": 21.1370,
        "lon": 79.0680,
        "plugs": [{"type": "AC", "power_kw": 7.2}, {"type": "AC", "power_kw": 7.2}],
    },
    {
        "id": "C3",
        "name": "Sadar",
        "lat": 21.1590,
        "lon": 79.0840,
        "plugs": [{"type": "DC", "power_kw": 60.0}],
    },
    {
        "id": "C4",
        "name": "Manish Nagar",
        "lat": 21.0960,
        "lon": 79.0680,
        "plugs": [{"type": "DC", "power_kw": 30.0}, {"type": "DC", "power_kw": 30.0}],
    },
    {
        "id": "C5",
        "name": "Wardhaman Nagar",
        "lat": 21.1260,
        "lon": 79.1230,
        "plugs": [{"type": "AC", "power_kw": 7.2}, {"type": "AC", "power_kw": 7.2}],
    },
    {
        "id": "C6",
        "name": "MIHAN Hub",
        "lat": 21.0710,
        "lon": 79.0260,
        "plugs": [
            {"type": "AC", "power_kw": 7.2},
            {"type": "AC", "power_kw": 7.2},
            {"type": "AC", "power_kw": 7.2},
            {"type": "AC", "power_kw": 7.2},
            {"type": "DC", "power_kw": 30.0},
        ],
    },
    {
        "id": "C7",
        "name": "Kamptee Road",
        "lat": 21.1790,
        "lon": 79.1240,
        "plugs": [{"type": "DC", "power_kw": 30.0}, {"type": "DC", "power_kw": 30.0}],
    },
    {
        "id": "C8",
        "name": "Itwari",
        "lat": 21.1440,
        "lon": 79.1130,
        "plugs": [{"type": "AC", "power_kw": 7.2}, {"type": "AC", "power_kw": 7.2}],
    },
    {
        "id": "C9",
        "name": "Sitabuldi Hub depot",
        "lat": 21.1458,
        "lon": 79.0882,
        "plugs": [
            {"type": "AC", "power_kw": 7.2},
            {"type": "AC", "power_kw": 7.2},
            {"type": "AC", "power_kw": 7.2},
            {"type": "AC", "power_kw": 7.2},
        ],
    },
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS84 points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def haversine_matrix_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Vectorized pairwise haversine distance matrix in km."""
    r = 6371.0
    phi = np.radians(lats)
    lam = np.radians(lons)
    dphi = phi[:, None] - phi[None, :]
    dlam = lam[:, None] - lam[None, :]
    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi[:, None]) * np.cos(phi[None, :]) * np.sin(dlam / 2.0) ** 2
    )
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def sample_customer_points(
    rng: np.random.Generator,
    points_per_area: int = 40,
    radius_km: float = 1.2,
) -> List[Dict[str, Any]]:
    """Sample customer delivery coordinates around each Nagpur area centre."""
    customers: List[Dict[str, Any]] = []
    idx = 1
    for area in CUSTOMER_AREAS:
        lat0, lon0 = area["lat"], area["lon"]
        cos_lat = math.cos(math.radians(lat0))
        for _ in range(points_per_area):
            # Uniform over disk of radius_km
            r_km = radius_km * math.sqrt(float(rng.random()))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            dlat = (r_km * math.cos(theta)) / 111.32
            dlon = (r_km * math.sin(theta)) / (111.32 * cos_lat)
            customers.append(
                {
                    "id": f"D{idx:03d}",
                    "area": area["name"],
                    "lat": round(lat0 + dlat, 6),
                    "lon": round(lon0 + dlon, 6),
                }
            )
            idx += 1
    return customers


def assign_nearest_hub(lat: float, lon: float, hubs: List[Dict[str, Any]]) -> int:
    """Return index (0..len(hubs)-1) of the nearest hub by haversine distance."""
    dists = [haversine_km(lat, lon, h["lat"], h["lon"]) for h in hubs]
    return int(np.argmin(dists))


def build_osm_data(
    output_dir: Path,
    hubs: List[Dict[str, Any]],
    chargers: List[Dict[str, Any]],
    customers: List[Dict[str, Any]],
    center_lat: float = 21.1458,
    center_lon: float = 79.0882,
    radius_m: float = 12000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Download OSMnx graph and compute Dijkstra shortest-path matrices."""
    import networkx as nx
    import osmnx as ox

    print(f"Downloading Nagpur drivable road graph ({radius_m / 1000:.1f} km radius)...")
    g = ox.graph_from_point((center_lat, center_lon), dist=radius_m, network_type="drive")
    g = ox.add_edge_speeds(g)
    g = ox.add_edge_travel_times(g)

    # Keep largest strongly connected component so every node is reachable from every other
    largest_scc = max(nx.strongly_connected_components(g), key=len)
    g = g.subgraph(largest_scc).copy()

    graph_path = output_dir / "nagpur.graphml"
    ox.save_graphml(g, graph_path)
    print(f"Saved GraphML ({g.number_of_nodes()} nodes, {g.number_of_edges()} edges) to {graph_path}")

    all_places = hubs + chargers + customers
    lats = [p["lat"] for p in all_places]
    lons = [p["lon"] for p in all_places]
    snapped_nodes = ox.nearest_nodes(g, X=lons, Y=lats)

    # Deduplicate key nodes while preserving order
    unique_nodes: List[int] = []
    node_to_key: Dict[int, int] = {}
    for place, osm_id in zip(all_places, snapped_nodes):
        osm_int = int(osm_id)
        if osm_int not in node_to_key:
            node_to_key[osm_int] = len(unique_nodes)
            unique_nodes.append(osm_int)
        place["osm_node_id"] = osm_int
        place["key_idx"] = node_to_key[osm_int]
        place["lat"] = float(g.nodes[osm_int]["y"])
        place["lon"] = float(g.nodes[osm_int]["x"])

    n = len(unique_nodes)
    dist_km = np.zeros((n, n), dtype=np.float64)
    time_min = np.zeros((n, n), dtype=np.float64)

    # Convert MultiDiGraph to simple DiGraph keeping min travel_time edge for fast Dijkstra
    dg = nx.DiGraph()
    for u, v, data in g.edges(data=True):
        t_sec = float(data.get("travel_time", 1.0))
        d_m = float(data.get("length", 1.0))
        if dg.has_edge(u, v):
            if t_sec < dg[u][v]["travel_time"]:
                dg[u][v]["travel_time"] = t_sec
                dg[u][v]["length"] = d_m
        else:
            dg.add_edge(u, v, travel_time=t_sec, length=d_m)

    print(f"Precomputing Dijkstra matrices for {n} key nodes...")
    for i, src in enumerate(unique_nodes):
        lengths, paths = nx.single_source_dijkstra(dg, src, weight="travel_time")
        for j, dst in enumerate(unique_nodes):
            if i == j:
                continue
            time_min[i, j] = lengths[dst] / 60.0
            path = paths[dst]
            total_m = sum(dg[path[k]][path[k + 1]]["length"] for k in range(len(path) - 1))
            dist_km[i, j] = total_m / 1000.0

    node_ids = np.array(unique_nodes, dtype=np.int64)
    return dist_km, time_min, node_ids, "osm"


def build_fallback_data(
    hubs: List[Dict[str, Any]],
    chargers: List[Dict[str, Any]],
    customers: List[Dict[str, Any]],
    rng: np.random.Generator,
    circuity: float = 1.35,
    speed_kmh: float = 22.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Build symmetric travel matrices from haversine * circuity with seeded noise."""
    warnings.warn(
        "Using offline fallback geometry (haversine * 1.35 circuity, 22 km/h urban speed). "
        "Routes will be straight lines.",
        UserWarning,
        stacklevel=2,
    )
    all_places = hubs + chargers + customers
    for idx, place in enumerate(all_places):
        place["key_idx"] = idx
        place["osm_node_id"] = idx

    lats = np.array([p["lat"] for p in all_places], dtype=np.float64)
    lons = np.array([p["lon"] for p in all_places], dtype=np.float64)
    raw_km = haversine_matrix_km(lats, lons)

    # Small symmetric seeded noise (±5%)
    n = len(all_places)
    noise = rng.uniform(0.95, 1.05, size=(n, n))
    sym_noise = 0.5 * (noise + noise.T)
    np.fill_diagonal(sym_noise, 1.0)

    dist_km = raw_km * circuity * sym_noise
    np.fill_diagonal(dist_km, 0.0)
    time_min = (dist_km / speed_kmh) * 60.0
    np.fill_diagonal(time_min, 0.0)

    node_ids = np.arange(n, dtype=np.int64)
    return dist_km, time_min, node_ids, "fallback"


def build_nagpur_dataset(
    output_dir: Path = Path("data/nagpur"),
    seed: int = 42,
    force_offline: bool = False,
) -> Dict[str, Any]:
    """Generate places.json and matrices.npz in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    hubs = [dict(h) for h in HUBS]
    chargers = [dict(c) for c in CHARGERS]
    customers = sample_customer_points(rng, points_per_area=40, radius_km=1.2)

    if not force_offline:
        try:
            dist_km, time_min, node_ids, geo_mode = build_osm_data(
                output_dir, hubs, chargers, customers
            )
        except Exception as exc:
            print(f"[WARNING] OSMnx download failed ({exc}); falling back to offline geometry.")
            dist_km, time_min, node_ids, geo_mode = build_fallback_data(
                hubs, chargers, customers, rng
            )
    else:
        dist_km, time_min, node_ids, geo_mode = build_fallback_data(
            hubs, chargers, customers, rng
        )

    for c in customers:
        c["nearest_hub_idx"] = assign_nearest_hub(c["lat"], c["lon"], hubs)
    for h in hubs:
        h["nearest_hub_idx"] = assign_nearest_hub(h["lat"], h["lon"], hubs)
    for ch in chargers:
        ch["nearest_hub_idx"] = assign_nearest_hub(ch["lat"], ch["lon"], hubs)

    n = len(node_ids)
    node_coords = [[0.0, 0.0] for _ in range(n)]
    node_zone = [0 for _ in range(n)]
    for p in hubs + chargers + customers:
        k = p["key_idx"]
        node_coords[k] = [p["lat"], p["lon"]]
        node_zone[k] = p["nearest_hub_idx"]

    matrices_path = output_dir / "matrices.npz"
    np.savez_compressed(
        matrices_path,
        dist_km=dist_km.astype(np.float32),
        time_min=time_min.astype(np.float32),
        node_ids=node_ids,
    )

    places_data = {
        "geo_mode": geo_mode,
        "city": "Nagpur",
        "center": [21.1458, 79.0882],
        "num_key_nodes": n,
        "hubs": hubs,
        "chargers": chargers,
        "customer_areas": CUSTOMER_AREAS,
        "customers": customers,
        "node_coords": node_coords,
        "node_zone": node_zone,
    }
    places_path = output_dir / "places.json"
    with places_path.open("w", encoding="utf-8") as f:
        json.dump(places_data, f, indent=2)

    summary = {
        "geo_mode": geo_mode,
        "num_hubs": len(hubs),
        "num_chargers": len(chargers),
        "num_customers": len(customers),
        "num_key_nodes": n,
        "max_dist_km": float(np.max(dist_km)),
        "mean_dist_km": float(np.mean(dist_km[dist_km > 0])) if np.any(dist_km > 0) else 0.0,
        "max_time_min": float(np.max(time_min)),
        "matrices_path": str(matrices_path),
        "places_path": str(places_path),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Nagpur EV fleet map & travel matrices.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/nagpur"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true", help="Force offline haversine fallback")
    args = parser.parse_args()

    summary = build_nagpur_dataset(
        output_dir=args.output_dir, seed=args.seed, force_offline=args.offline
    )
    print("\n=== Nagpur Data Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
