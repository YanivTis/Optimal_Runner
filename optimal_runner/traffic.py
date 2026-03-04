"""Time-aware traffic pattern model.

Learns and predicts traffic intensity for each street segment based on:
- Time of day (24 one-hour buckets)
- Day of week (weekday vs. weekend)
- Historical observations (exponential moving average)

The model produces a traffic multiplier (0.0 = empty, 1.0 = peak congestion)
that scales the interruption penalty in the A* cost function.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Default traffic profiles (priors before any learning)
# ---------------------------------------------------------------------------

def _default_weekday_profile() -> list[float]:
    """Hourly traffic intensity 0-23h for a typical weekday (0.0-1.0)."""
    return [
        # 0    1     2     3     4     5     6     7     8     9    10    11
        0.05, 0.03, 0.02, 0.02, 0.03, 0.10, 0.35, 0.70, 0.90, 0.60, 0.40, 0.35,
        # 12   13    14    15    16    17    18    19    20    21    22    23
        0.45, 0.40, 0.38, 0.50, 0.75, 0.95, 0.80, 0.55, 0.35, 0.20, 0.12, 0.07,
    ]


def _default_weekend_profile() -> list[float]:
    """Hourly traffic intensity 0-23h for a typical weekend day."""
    return [
        # 0    1     2     3     4     5     6     7     8     9    10    11
        0.05, 0.03, 0.02, 0.02, 0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.50,
        # 12   13    14    15    16    17    18    19    20    21    22    23
        0.55, 0.55, 0.50, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.18, 0.10, 0.06,
    ]


# Road-type base traffic weights — major roads carry more traffic
ROAD_TYPE_WEIGHT: dict[str, float] = {
    "motorway": 1.0,
    "trunk": 0.9,
    "primary": 0.8,
    "secondary": 0.65,
    "tertiary": 0.45,
    "residential": 0.20,
    "living_street": 0.10,
    "path": 0.0,
    "footway": 0.0,
    "cycleway": 0.02,
    "pedestrian": 0.0,
    "track": 0.01,
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EdgeTrafficProfile:
    """Learned traffic profile for a single edge."""
    weekday: list[float] = field(default_factory=_default_weekday_profile)
    weekend: list[float] = field(default_factory=_default_weekend_profile)
    observation_count: int = 0

    def intensity_at(self, hour: int, is_weekend: bool) -> float:
        """Return traffic intensity (0.0-1.0) for the given time."""
        profile = self.weekend if is_weekend else self.weekday
        return profile[hour % 24]

    def update(self, hour: int, is_weekend: bool, observed: float,
               alpha: float = 0.1) -> None:
        """Exponential moving average update from an observation."""
        profile = self.weekend if is_weekend else self.weekday
        h = hour % 24
        profile[h] = (1 - alpha) * profile[h] + alpha * observed
        self.observation_count += 1


@dataclass
class TrafficModel:
    """Collection of per-edge traffic profiles with time-aware predictions.

    The model can:
    1. Predict traffic intensity for any edge at any time
    2. Learn from observations (real or simulated)
    3. Persist to / load from disk
    """
    edge_profiles: dict[str, EdgeTrafficProfile] = field(default_factory=dict)
    # Regional scaling factors learned from aggregate data
    region_weekday: list[float] = field(default_factory=_default_weekday_profile)
    region_weekend: list[float] = field(default_factory=_default_weekend_profile)

    @staticmethod
    def _edge_key(u: int | str, v: int | str) -> str:
        """Canonical key for an edge (order-independent for undirected)."""
        a, b = str(u), str(v)
        return f"{min(a,b)}-{max(a,b)}"

    def predict(self, u: int | str, v: int | str,
                hour: int, is_weekend: bool,
                highway_type: str = "") -> float:
        """Predict traffic intensity (0.0-1.0) for an edge at a given time.

        Combines:
        - Edge-specific learned profile (if available)
        - Road-type base weight
        - Regional time-of-day profile (fallback)
        """
        key = self._edge_key(u, v)
        road_weight = ROAD_TYPE_WEIGHT.get(highway_type, 0.3)

        if key in self.edge_profiles:
            profile = self.edge_profiles[key]
            time_factor = profile.intensity_at(hour, is_weekend)
        else:
            # Fallback to regional profile
            regional = self.region_weekend if is_weekend else self.region_weekday
            time_factor = regional[hour % 24]

        return min(1.0, road_weight * time_factor)

    def record_observation(self, u: int | str, v: int | str,
                           hour: int, is_weekend: bool,
                           observed_intensity: float) -> None:
        """Record a traffic observation for learning."""
        key = self._edge_key(u, v)
        if key not in self.edge_profiles:
            self.edge_profiles[key] = EdgeTrafficProfile()
        self.edge_profiles[key].update(hour, is_weekend, observed_intensity)

    def traffic_penalty(self, u: int | str, v: int | str,
                        hour: int, is_weekend: bool,
                        highway_type: str = "") -> float:
        """Convert traffic prediction to a penalty addend (0-50 scale).

        This is added on top of the static interruption penalty.
        A road with intensity 1.0 gets +50 penalty; 0.0 gets +0.
        """
        intensity = self.predict(u, v, hour, is_weekend, highway_type)
        return intensity * 50.0

    # -- Persistence --------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialize model to JSON."""
        data = {
            "region_weekday": self.region_weekday,
            "region_weekend": self.region_weekend,
            "edges": {},
        }
        for key, profile in self.edge_profiles.items():
            data["edges"][key] = {
                "weekday": profile.weekday,
                "weekend": profile.weekend,
                "observations": profile.observation_count,
            }
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> TrafficModel:
        """Deserialize model from JSON."""
        raw = json.loads(Path(path).read_text())
        model = cls(
            region_weekday=raw.get("region_weekday", _default_weekday_profile()),
            region_weekend=raw.get("region_weekend", _default_weekend_profile()),
        )
        for key, edata in raw.get("edges", {}).items():
            model.edge_profiles[key] = EdgeTrafficProfile(
                weekday=edata["weekday"],
                weekend=edata["weekend"],
                observation_count=edata.get("observations", 0),
            )
        return model


# ---------------------------------------------------------------------------
# Simulation: generate synthetic training data from defaults + road types
# ---------------------------------------------------------------------------

def simulate_traffic_data(graph_edges: list[dict[str, Any]],
                          model: TrafficModel | None = None,
                          noise: float = 0.05) -> TrafficModel:
    """Populate a traffic model with simulated observations.

    For each edge, generates 24*2 observations (each hour, weekday + weekend)
    with Gaussian noise, weighted by road type.

    Args:
        graph_edges: list of dicts with keys: u, v, highway
        model: existing model to update (creates new if None)
        noise: std-dev of Gaussian noise added to observations
    """
    import random

    if model is None:
        model = TrafficModel()

    for edge in graph_edges:
        u, v = edge["u"], edge["v"]
        hw = edge.get("highway", "residential")
        road_w = ROAD_TYPE_WEIGHT.get(hw, 0.3)

        for is_weekend in (False, True):
            base = _default_weekend_profile() if is_weekend else _default_weekday_profile()
            for hour in range(24):
                observed = road_w * base[hour] + random.gauss(0, noise)
                observed = max(0.0, min(1.0, observed))
                model.record_observation(u, v, hour, is_weekend, observed)

    return model
