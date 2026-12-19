"""Precomputed travel distance/time lookups and lazy display polyline cache."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


class NagpurGeo:
    """Fast read-only lookup over precomputed Nagpur matrices and places."""

    def __init__(self, data_dir: str | Path = "data/nagpur") -> None:
        self.data_dir = Path(data_dir)
        places_path = self.data_dir / "places.json"
        matrices_path = self.data_dir / "matrices.npz"

        with places_path.open("r", encoding="utf-8") as f:
            self.places: Dict[str, Any] = json.load(f)

        npz = np.load(matrices_path)
        self.dist_km: np.ndarray = np.asarray(npz["dist_km"], dtype=np.float64)
        self.time_min: np.ndarray = np.asarray(npz["time_min"], dtype=np.float64)
        self._dist_list: List[List[float]] = self.dist_km.tolist()
        self._time_list: List[List[float]] = self.time_min.tolist()
        self.node_ids: np.ndarray = np.asarray(npz["node_ids"], dtype=np.int64)

        self.geo_mode: str = self.places["geo_mode"]
        self.approximate_geography: bool = self.geo_mode != "osm"
        self.hubs: List[Dict[str, Any]] = self.places["hubs"]
        self.chargers: List[Dict[str, Any]] = self.places["chargers"]
        self.customers: List[Dict[str, Any]] = self.places["customers"]
        self.node_coords: np.ndarray = np.asarray(self.places["node_coords"], dtype=np.float64)
        self.node_zone: np.ndarray = np.asarray(self.places["node_zone"], dtype=np.int64)

        self.hub_keys: List[int] = [int(h["key_idx"]) for h in self.hubs]
        self.charger_keys: List[int] = [int(c["key_idx"]) for c in self.chargers]
        self.customer_keys: List[int] = [int(c["key_idx"]) for c in self.customers]

        # Normalized coordinate bounds for RL observations
        self.lat_min = float(np.min(self.node_coords[:, 0]))
        self.lat_max = float(np.max(self.node_coords[:, 0]))
        self.lon_min = float(np.min(self.node_coords[:, 1]))
        self.lon_max = float(np.max(self.node_coords[:, 1]))

        self._graph = None

    def dist(self, u_key: int, v_key: int) -> float:
        return self._dist_list[u_key][v_key]

    def time(self, u_key: int, v_key: int) -> float:
        return self._time_list[u_key][v_key]

    def coords(self, key_idx: int) -> Tuple[float, float]:
        row = self.node_coords[key_idx]
        return float(row[0]), float(row[1])

    def norm_coords(self, key_idx: int) -> Tuple[float, float]:
        lat, lon = self.coords(key_idx)
        lat_span = max(self.lat_max - self.lat_min, 1e-6)
        lon_span = max(self.lon_max - self.lon_min, 1e-6)
        nx = 2.0 * ((lon - self.lon_min) / lon_span) - 1.0
        ny = 2.0 * ((lat - self.lat_min) / lat_span) - 1.0
        return nx, ny

    def zone(self, key_idx: int) -> int:
        return int(self.node_zone[key_idx])

    def _load_graph_if_available(self) -> Any:
        if self._graph is not None:
            return self._graph
        graph_path = self.data_dir / "nagpur.graphml"
        if self.geo_mode == "osm" and graph_path.exists():
            try:
                import osmnx as ox

                self._graph = ox.load_graphml(graph_path)
            except Exception:
                self._graph = None
        return self._graph

    @lru_cache(maxsize=4096)
    def route_polyline(self, from_key: int, to_key: int) -> List[List[float]]:
        """Return display polyline [[lat, lon], ...] between two key nodes (lazily cached)."""
        c_from = list(self.coords(from_key))
        c_to = list(self.coords(to_key))
        if from_key == to_key:
            return [c_from]

        g = self._load_graph_if_available()
        if g is not None:
            try:
                import networkx as nx

                src_osm = int(self.node_ids[from_key])
                dst_osm = int(self.node_ids[to_key])
                path = nx.shortest_path(g, src_osm, dst_osm, weight="travel_time")
                return [[float(g.nodes[n]["y"]), float(g.nodes[n]["x"])] for n in path]
            except Exception:
                pass
        return [c_from, c_to]

    def route_avoiding_closures(
        self,
        from_key: int,
        to_key: int,
        closed_edges: Optional[Iterable[Tuple[int, int]]] = None,
    ) -> Tuple[float, float, List[List[float]]]:
        """Return (dist_km, time_min, polyline) rerouting around closed graph edges if OSM graph is loaded."""
        if not closed_edges:
            return self.dist(from_key, to_key), self.time(from_key, to_key), self.route_polyline(from_key, to_key)
        g = self._load_graph_if_available()
        if g is not None:
            try:
                import networkx as nx

                closed_set = {(int(u), int(v)) for u, v in closed_edges}
                g_open = g.edge_subgraph([(u, v, k) for u, v, k in g.edges(keys=True) if (u, v) not in closed_set])
                src_osm = int(self.node_ids[from_key])
                dst_osm = int(self.node_ids[to_key])
                path = nx.shortest_path(g_open, src_osm, dst_osm, weight="travel_time")
                dist_m = 0.0
                time_s = 0.0
                for a, b in zip(path[:-1], path[1:]):
                    best_edge = min(g_open[a][b].values(), key=lambda d: float(d.get("travel_time", 1.0)))
                    dist_m += float(best_edge.get("length", 0.0))
                    time_s += float(best_edge.get("travel_time", 0.0))
                poly = [[float(g.nodes[n]["y"]), float(g.nodes[n]["x"])] for n in path]
                return dist_m / 1000.0, time_s / 60.0, poly
            except Exception:
                pass
        return self.dist(from_key, to_key), self.time(from_key, to_key), self.route_polyline(from_key, to_key)
