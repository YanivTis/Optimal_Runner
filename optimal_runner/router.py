"""A* pathfinding with interruption-aware heuristic.

Supports two modes:
1. Static-only (original): uses pre-computed edge costs
2. Traffic-aware: adds real-time traffic penalties that vary as the runner
   progresses through the route (time ticks forward per edge traversal)
"""

from __future__ import annotations

import heapq
import math
from typing import Any

from .graph import StreetGraph, haversine, compute_edge_cost
from .traffic import TrafficModel


def _heuristic(graph: StreetGraph, node: int | str, goal: int | str) -> float:
    """Admissible heuristic: straight-line distance (always <= true cost)."""
    a = graph.G.nodes[node]
    b = graph.G.nodes[goal]
    return haversine(a["lat"], a["lon"], b["lat"], b["lon"])


def _edge_cost_with_traffic(edata: dict, traffic_model: TrafficModel,
                            u: int | str, v: int | str,
                            clock_hour: int, is_weekend: bool) -> float:
    """Compute edge cost including time-aware traffic penalty."""
    static_penalty = edata.get("penalty", 0.0)
    highway = edata.get("tags", {}).get("highway", "")
    traffic_penalty = traffic_model.traffic_penalty(
        u, v, clock_hour, is_weekend, highway)
    total_penalty = static_penalty + traffic_penalty
    return compute_edge_cost(edata["length_m"], total_penalty)


def _elapsed_to_hour(start_hour: int, start_minute: int,
                     elapsed_seconds: float) -> int:
    """Convert start time + elapsed seconds to current clock hour."""
    total_min = start_hour * 60 + start_minute + elapsed_seconds / 60.0
    return int(total_min // 60) % 24


def astar(graph: StreetGraph, start: int | str, goal: int | str,
          traffic_model: TrafficModel | None = None,
          start_hour: int = 7, start_minute: int = 0,
          is_weekend: bool = False,
          pace_min_per_km: float = 5.5,
          ) -> tuple[list[int | str], float, float]:
    """Find the least-interrupted path from *start* to *goal*.

    When traffic_model is provided, edge costs are computed dynamically
    based on the clock time the runner would reach each edge.

    Returns:
        (path, total_cost, total_distance_m)
        path is a list of node IDs from start to goal.
    Raises:
        ValueError if no path exists.
    """
    G = graph.G
    use_traffic = traffic_model is not None
    speed_mps = 1000.0 / (pace_min_per_km * 60.0) if use_traffic else 0

    open_set: list[tuple[float, int, int | str]] = []
    counter = 0  # tiebreaker
    heapq.heappush(open_set, (0.0, counter, start))

    came_from: dict[int | str, int | str] = {}
    g_score: dict[int | str, float] = {start: 0.0}
    dist: dict[int | str, float] = {start: 0.0}
    elapsed: dict[int | str, float] = {start: 0.0}  # seconds from start

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, g_score[goal], dist[goal]

        for neighbor in G.neighbors(current):
            edata = G.edges[current, neighbor]
            edge_dist = edata["length_m"]

            if use_traffic:
                clock_h = _elapsed_to_hour(
                    start_hour, start_minute, elapsed.get(current, 0.0))
                edge_cost = _edge_cost_with_traffic(
                    edata, traffic_model, current, neighbor,
                    clock_h, is_weekend)
            else:
                edge_cost = edata["cost"]

            tentative = g_score[current] + edge_cost
            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                dist[neighbor] = dist[current] + edge_dist
                if use_traffic:
                    traverse_time = edge_dist / speed_mps if speed_mps > 0 else 0
                    elapsed[neighbor] = elapsed.get(current, 0.0) + traverse_time
                f = tentative + _heuristic(graph, neighbor, goal)
                counter += 1
                heapq.heappush(open_set, (f, counter, neighbor))

    raise ValueError(f"No path from {start} to {goal}")


def astar_distance_limited(graph: StreetGraph, start: int | str,
                           max_distance_m: float,
                           traffic_model: TrafficModel | None = None,
                           start_hour: int = 7, start_minute: int = 0,
                           is_weekend: bool = False,
                           pace_min_per_km: float = 5.5,
                           ) -> dict[int | str, tuple[list[int | str], float, float]]:
    """Dijkstra-like expansion from *start* up to *max_distance_m*.

    Returns dict mapping reachable node_id -> (path, cost, distance_m).
    Used by the loop/out-and-back generators to find candidate turnaround
    points within a target distance budget.
    """
    G = graph.G
    use_traffic = traffic_model is not None
    speed_mps = 1000.0 / (pace_min_per_km * 60.0) if use_traffic else 0

    open_set: list[tuple[float, int, int | str]] = []
    counter = 0
    heapq.heappush(open_set, (0.0, counter, start))

    came_from: dict[int | str, int | str] = {}
    g_score: dict[int | str, float] = {start: 0.0}
    dist: dict[int | str, float] = {start: 0.0}
    elapsed_map: dict[int | str, float] = {start: 0.0}
    results: dict[int | str, tuple[list[int | str], float, float]] = {}

    while open_set:
        cost_so_far, _, current = heapq.heappop(open_set)

        if current in results:
            continue

        # Reconstruct path for this node
        path = [current]
        node = current
        while node in came_from:
            node = came_from[node]
            path.append(node)
        path.reverse()
        results[current] = (path, g_score[current], dist[current])

        if dist[current] >= max_distance_m:
            continue  # don't expand further

        for neighbor in G.neighbors(current):
            edata = G.edges[current, neighbor]
            new_dist = dist[current] + edata["length_m"]
            if new_dist > max_distance_m:
                continue

            if use_traffic:
                clock_h = _elapsed_to_hour(
                    start_hour, start_minute, elapsed_map.get(current, 0.0))
                edge_cost = _edge_cost_with_traffic(
                    edata, traffic_model, current, neighbor,
                    clock_h, is_weekend)
            else:
                edge_cost = edata["cost"]

            tentative = g_score[current] + edge_cost
            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                dist[neighbor] = new_dist
                if use_traffic:
                    traverse_time = edata["length_m"] / speed_mps if speed_mps > 0 else 0
                    elapsed_map[neighbor] = elapsed_map.get(current, 0.0) + traverse_time
                counter += 1
                heapq.heappush(open_set, (tentative, counter, neighbor))

    return results
