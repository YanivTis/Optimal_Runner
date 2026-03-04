"""A* pathfinding with interruption-aware heuristic."""

from __future__ import annotations

import heapq
import math
from typing import Any

from .graph import StreetGraph, haversine


def _heuristic(graph: StreetGraph, node: int | str, goal: int | str) -> float:
    """Admissible heuristic: straight-line distance (always <= true cost)."""
    a = graph.G.nodes[node]
    b = graph.G.nodes[goal]
    return haversine(a["lat"], a["lon"], b["lat"], b["lon"])


def astar(graph: StreetGraph, start: int | str, goal: int | str
          ) -> tuple[list[int | str], float, float]:
    """Find the least-interrupted path from *start* to *goal*.

    Returns:
        (path, total_cost, total_distance_m)
        path is a list of node IDs from start to goal.
    Raises:
        ValueError if no path exists.
    """
    G = graph.G
    open_set: list[tuple[float, int, int | str]] = []
    counter = 0  # tiebreaker
    heapq.heappush(open_set, (0.0, counter, start))

    came_from: dict[int | str, int | str] = {}
    g_score: dict[int | str, float] = {start: 0.0}
    dist: dict[int | str, float] = {start: 0.0}

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current == goal:
            # Reconstruct path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, g_score[goal], dist[goal]

        for neighbor in G.neighbors(current):
            edata = G.edges[current, neighbor]
            edge_cost = edata["cost"]
            edge_dist = edata["length_m"]

            tentative = g_score[current] + edge_cost
            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                dist[neighbor] = dist[current] + edge_dist
                f = tentative + _heuristic(graph, neighbor, goal)
                counter += 1
                heapq.heappush(open_set, (f, counter, neighbor))

    raise ValueError(f"No path from {start} to {goal}")


def astar_distance_limited(graph: StreetGraph, start: int | str,
                           max_distance_m: float
                           ) -> dict[int | str, tuple[list[int | str], float, float]]:
    """Dijkstra-like expansion from *start* up to *max_distance_m*.

    Returns dict mapping reachable node_id -> (path, cost, distance_m).
    Used by the loop/out-and-back generators to find candidate turnaround
    points within a target distance budget.
    """
    G = graph.G
    open_set: list[tuple[float, int, int | str]] = []
    counter = 0
    heapq.heappush(open_set, (0.0, counter, start))

    came_from: dict[int | str, int | str] = {}
    g_score: dict[int | str, float] = {start: 0.0}
    dist: dict[int | str, float] = {start: 0.0}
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
            tentative = g_score[current] + edata["cost"]
            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                dist[neighbor] = new_dist
                counter += 1
                heapq.heappush(open_set, (tentative, counter, neighbor))

    return results
