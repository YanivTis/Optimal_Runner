"""Route simulation engine.

Simulates a runner traversing a route at a given pace, tracking how traffic
conditions change as time progresses along the run. This gives a much more
realistic interruption score than a static snapshot because:

- A run starting at 5:45 AM might hit rush hour by mile 3
- Weekend vs. weekday makes a massive difference
- Major intersections that are quiet at 6 AM become gauntlets by 7:30 AM

The simulation ticks through each edge of the route, advances the clock
by the runner's traversal time, and accumulates the time-aware penalty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .graph import StreetGraph, haversine, compute_edge_penalty
from .traffic import TrafficModel


# ---------------------------------------------------------------------------
# Runner pace model
# ---------------------------------------------------------------------------

DEFAULT_PACE_MIN_PER_KM = 5.5   # ~8:51/mi — average recreational runner
DEFAULT_PACE_MIN_PER_MI = 8.85


def pace_to_speed_mps(pace_min_per_km: float) -> float:
    """Convert runner pace to metres per second."""
    return 1000.0 / (pace_min_per_km * 60.0)


# ---------------------------------------------------------------------------
# Simulation result
# ---------------------------------------------------------------------------

@dataclass
class SimulationTick:
    """One edge traversal in the simulation."""
    edge_u: int | str
    edge_v: int | str
    distance_m: float
    elapsed_seconds: float
    clock_hour: int
    clock_minute: int
    static_penalty: float
    traffic_intensity: float
    traffic_penalty: float
    combined_penalty: float


@dataclass
class SimulationResult:
    """Full simulation output for a route."""
    ticks: list[SimulationTick] = field(default_factory=list)
    total_distance_m: float = 0.0
    total_time_seconds: float = 0.0
    total_static_penalty: float = 0.0
    total_traffic_penalty: float = 0.0
    total_combined_penalty: float = 0.0
    avg_traffic_intensity: float = 0.0
    peak_traffic_intensity: float = 0.0
    peak_traffic_location: tuple[float, float] | None = None

    @property
    def total_time_minutes(self) -> float:
        return self.total_time_seconds / 60.0

    @property
    def improvement_vs_static(self) -> float:
        """How much better/worse the time-aware score is vs static-only.

        Positive = traffic model found more penalties than static alone.
        """
        if self.total_static_penalty == 0:
            return 0.0
        return (self.total_combined_penalty - self.total_static_penalty) / self.total_static_penalty * 100


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------

def simulate_run(graph: StreetGraph,
                 path: list[int | str],
                 traffic_model: TrafficModel,
                 start_hour: int = 7,
                 start_minute: int = 0,
                 is_weekend: bool = False,
                 pace_min_per_km: float = DEFAULT_PACE_MIN_PER_KM,
                 ) -> SimulationResult:
    """Simulate a runner traversing *path* and accumulate time-aware penalties.

    Args:
        graph: the street network
        path: ordered list of node IDs the runner follows
        traffic_model: learned traffic model
        start_hour: departure hour (0-23)
        start_minute: departure minute (0-59)
        is_weekend: weekend flag
        pace_min_per_km: runner's pace

    Returns:
        SimulationResult with per-edge ticks and aggregate scores.
    """
    speed_mps = pace_to_speed_mps(pace_min_per_km)
    elapsed = 0.0
    result = SimulationResult()
    G = graph.G

    intensities: list[float] = []
    peak_intensity = 0.0
    peak_loc = None

    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edata = G.edges[u, v]
        distance_m = edata["length_m"]
        edge_tags = edata.get("tags", {})
        highway = edge_tags.get("highway", "")

        # Time it takes the runner to cross this edge
        traverse_seconds = distance_m / speed_mps if speed_mps > 0 else 0
        # Current clock time
        total_minutes = start_hour * 60 + start_minute + elapsed / 60.0
        clock_hour = int(total_minutes // 60) % 24
        clock_minute = int(total_minutes % 60)

        # Static penalty (from existing model)
        static_penalty = edata.get("penalty", 0.0)

        # Time-aware traffic penalty
        traffic_intensity = traffic_model.predict(
            u, v, clock_hour, is_weekend, highway)
        traffic_penalty = traffic_model.traffic_penalty(
            u, v, clock_hour, is_weekend, highway)

        # Combined: static penalty + traffic penalty
        combined = static_penalty + traffic_penalty

        intensities.append(traffic_intensity)
        if traffic_intensity > peak_intensity:
            peak_intensity = traffic_intensity
            u_data = G.nodes[u]
            peak_loc = (u_data["lat"], u_data["lon"])

        tick = SimulationTick(
            edge_u=u,
            edge_v=v,
            distance_m=distance_m,
            elapsed_seconds=elapsed,
            clock_hour=clock_hour,
            clock_minute=clock_minute,
            static_penalty=static_penalty,
            traffic_intensity=traffic_intensity,
            traffic_penalty=traffic_penalty,
            combined_penalty=combined,
        )
        result.ticks.append(tick)

        elapsed += traverse_seconds
        result.total_distance_m += distance_m
        result.total_static_penalty += static_penalty
        result.total_traffic_penalty += traffic_penalty
        result.total_combined_penalty += combined

    result.total_time_seconds = elapsed
    result.peak_traffic_intensity = peak_intensity
    result.peak_traffic_location = peak_loc
    if intensities:
        result.avg_traffic_intensity = sum(intensities) / len(intensities)

    return result


# ---------------------------------------------------------------------------
# Compare departure times
# ---------------------------------------------------------------------------

def find_best_departure(graph: StreetGraph,
                        path: list[int | str],
                        traffic_model: TrafficModel,
                        is_weekend: bool = False,
                        pace_min_per_km: float = DEFAULT_PACE_MIN_PER_KM,
                        candidate_hours: list[int] | None = None,
                        ) -> list[dict]:
    """Simulate the same route at different departure times and rank them.

    Returns a list of dicts sorted by combined_penalty (best first):
        [{"hour": 6, "minute": 0, "combined_penalty": ..., "avg_intensity": ...}, ...]
    """
    if candidate_hours is None:
        candidate_hours = [5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20]

    results = []
    for hour in candidate_hours:
        sim = simulate_run(graph, path, traffic_model,
                           start_hour=hour, start_minute=0,
                           is_weekend=is_weekend,
                           pace_min_per_km=pace_min_per_km)
        results.append({
            "hour": hour,
            "minute": 0,
            "combined_penalty": round(sim.total_combined_penalty, 1),
            "traffic_penalty": round(sim.total_traffic_penalty, 1),
            "avg_intensity": round(sim.avg_traffic_intensity, 3),
            "peak_intensity": round(sim.peak_traffic_intensity, 3),
            "time_minutes": round(sim.total_time_minutes, 1),
        })

    results.sort(key=lambda x: x["combined_penalty"])
    return results
