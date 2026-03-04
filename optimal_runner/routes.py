"""High-level route generators: loop, out-and-back, point-to-point."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .graph import StreetGraph, haversine
from .router import astar, astar_distance_limited
from .traffic import TrafficModel


@dataclass
class Route:
    """A complete running route."""
    nodes: list[int | str]
    coords: list[tuple[float, float]]   # [(lat, lon), ...]
    total_distance_m: float
    total_cost: float
    mode: str                            # "loop" | "out_and_back" | "point_to_point"
    departure_hour: int | None = None
    is_weekend: bool | None = None


def _node_coords(graph: StreetGraph, node_id: int | str) -> tuple[float, float]:
    d = graph.G.nodes[node_id]
    return d["lat"], d["lon"]


def _path_coords(graph: StreetGraph, nodes: list[int | str]) -> list[tuple[float, float]]:
    return [_node_coords(graph, n) for n in nodes]


# ---------------------------------------------------------------------------
# Point-to-point
# ---------------------------------------------------------------------------

def plan_point_to_point(graph: StreetGraph,
                        start_lat: float, start_lon: float,
                        end_lat: float, end_lon: float,
                        traffic_model: TrafficModel | None = None,
                        start_hour: int = 7, is_weekend: bool = False,
                        ) -> Route:
    """Least-interrupted route between two locations."""
    start = graph.nearest_node(start_lat, start_lon)
    end = graph.nearest_node(end_lat, end_lon)
    path, cost, dist = astar(graph, start, end,
                             traffic_model=traffic_model,
                             start_hour=start_hour, is_weekend=is_weekend)
    return Route(
        nodes=path,
        coords=_path_coords(graph, path),
        total_distance_m=dist,
        total_cost=cost,
        mode="point_to_point",
        departure_hour=start_hour if traffic_model else None,
        is_weekend=is_weekend if traffic_model else None,
    )


# ---------------------------------------------------------------------------
# Out-and-back
# ---------------------------------------------------------------------------

def plan_out_and_back(graph: StreetGraph,
                      start_lat: float, start_lon: float,
                      target_distance_m: float,
                      traffic_model: TrafficModel | None = None,
                      start_hour: int = 7, is_weekend: bool = False,
                      ) -> Route:
    """Run out ~half the distance, turn around, come back the same way."""
    start = graph.nearest_node(start_lat, start_lon)
    half = target_distance_m / 2.0

    reachable = astar_distance_limited(graph, start, half,
                                       traffic_model=traffic_model,
                                       start_hour=start_hour,
                                       is_weekend=is_weekend)
    if not reachable:
        raise ValueError("No reachable nodes within target distance")

    # Pick the node closest to half-distance
    best_node = None
    best_gap = float("inf")
    for nid, (path, cost, d) in reachable.items():
        gap = abs(d - half)
        if gap < best_gap:
            best_gap = gap
            best_node = nid

    out_path, out_cost, out_dist = reachable[best_node]
    # Return path is the reverse
    full_path = out_path + list(reversed(out_path[:-1]))
    full_dist = out_dist * 2
    full_cost = out_cost * 2

    return Route(
        nodes=full_path,
        coords=_path_coords(graph, full_path),
        total_distance_m=full_dist,
        total_cost=full_cost,
        mode="out_and_back",
        departure_hour=start_hour if traffic_model else None,
        is_weekend=is_weekend if traffic_model else None,
    )


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------

def plan_loop(graph: StreetGraph,
              start_lat: float, start_lon: float,
              target_distance_m: float,
              num_candidates: int = 8,
              traffic_model: TrafficModel | None = None,
              start_hour: int = 7, is_weekend: bool = False,
              ) -> Route:
    """Generate a circular route of approximately *target_distance_m*.

    Strategy:
    1. Expand from start up to ~40% of target distance.
    2. Pick candidate waypoints spread in different compass directions.
    3. For each candidate pair (A, B), route start->A->B->start.
    4. Return the route whose total distance is closest to the target.
    """
    start = graph.nearest_node(start_lat, start_lon)
    start_lat_r, start_lon_r = _node_coords(graph, start)

    traffic_kw = dict(traffic_model=traffic_model, start_hour=start_hour,
                      is_weekend=is_weekend)

    budget = target_distance_m * 0.4
    reachable = astar_distance_limited(graph, start, budget, **traffic_kw)

    if len(reachable) < 3:
        return plan_out_and_back(graph, start_lat, start_lon, target_distance_m,
                                **traffic_kw)

    # Bin candidates by compass bearing from start
    def bearing_to(nid: int | str) -> float:
        lat2, lon2 = _node_coords(graph, nid)
        dlat = math.radians(lat2 - start_lat_r)
        dlon = math.radians(lon2 - start_lon_r)
        x = math.sin(dlon) * math.cos(math.radians(lat2))
        y = (math.cos(math.radians(start_lat_r)) * math.sin(math.radians(lat2))
             - math.sin(math.radians(start_lat_r)) * math.cos(math.radians(lat2)) * math.cos(dlon))
        return math.degrees(math.atan2(x, y)) % 360

    # Get nodes at reasonable distance (20%-40% of target)
    min_dist = target_distance_m * 0.15
    candidates = []
    for nid, (path, cost, d) in reachable.items():
        if nid == start or d < min_dist:
            continue
        candidates.append((nid, bearing_to(nid), d))

    if len(candidates) < 2:
        return plan_out_and_back(graph, start_lat, start_lon, target_distance_m,
                                **traffic_kw)

    # Sort by bearing, pick spread-out waypoints
    candidates.sort(key=lambda x: x[1])

    best_route = None
    best_gap = float("inf")

    # Try pairs of candidates ~90-180 degrees apart
    for i in range(min(len(candidates), num_candidates)):
        wp_a = candidates[i][0]
        for j in range(i + 1, min(len(candidates), num_candidates)):
            wp_b = candidates[j][0]
            angle_diff = abs(candidates[i][1] - candidates[j][1])
            if angle_diff > 180:
                angle_diff = 360 - angle_diff
            if angle_diff < 60:
                continue  # want spread-out waypoints

            try:
                p1, c1, d1 = astar(graph, start, wp_a, **traffic_kw)
                p2, c2, d2 = astar(graph, wp_a, wp_b, **traffic_kw)
                p3, c3, d3 = astar(graph, wp_b, start, **traffic_kw)
            except ValueError:
                continue

            total_dist = d1 + d2 + d3
            total_cost = c1 + c2 + c3
            gap = abs(total_dist - target_distance_m)

            if gap < best_gap:
                best_gap = gap
                full_path = p1 + p2[1:] + p3[1:]
                best_route = Route(
                    nodes=full_path,
                    coords=_path_coords(graph, full_path),
                    total_distance_m=total_dist,
                    total_cost=total_cost,
                    mode="loop",
                    departure_hour=start_hour if traffic_model else None,
                    is_weekend=is_weekend if traffic_model else None,
                )

    if best_route is None:
        return plan_out_and_back(graph, start_lat, start_lon, target_distance_m,
                                **traffic_kw)

    return best_route
