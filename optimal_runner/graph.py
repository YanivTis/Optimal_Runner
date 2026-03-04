"""Street network graph with interruption-aware edge scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import networkx as nx


# ---------------------------------------------------------------------------
# Penalty constants (tuneable)
# ---------------------------------------------------------------------------

PENALTIES: dict[str, float] = {
    "traffic_signals": 50,
    "stop": 20,
    "crossing_primary": 40,
    "crossing_secondary": 25,
    "no_sidewalk": 15,
    "high_speed": 30,        # maxspeed > 35 mph / 56 kph
    "residential_bonus": -5,
    "path_bonus": -10,
}

# OSM highway types considered "major" when crossed at an intersection
MAJOR_ROAD_TYPES = {"primary", "primary_link", "secondary", "secondary_link",
                    "trunk", "trunk_link", "tertiary", "tertiary_link"}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Node:
    """A point in the street network (intersection or waypoint)."""
    id: int | str
    lat: float
    lon: float
    tags: dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    """A street segment between two nodes."""
    u: int | str
    v: int | str
    length_m: float
    tags: dict[str, Any] = field(default_factory=dict)
    penalty: float = 0.0
    cost: float = 0.0


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _parse_speed(value: str | int | float | None) -> float | None:
    """Return speed in mph, or None if unparseable."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    value = str(value).strip().lower()
    if value.endswith("mph"):
        try:
            return float(value.replace("mph", "").strip())
        except ValueError:
            return None
    if value.endswith("kph") or value.endswith("km/h"):
        try:
            kph = float(value.replace("kph", "").replace("km/h", "").strip())
            return kph * 0.621371
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def compute_edge_penalty(edge_tags: dict[str, Any],
                         node_u_tags: dict[str, Any],
                         node_v_tags: dict[str, Any]) -> float:
    """Score a single edge for running-interruption penalty.

    Returns a non-negative penalty value (higher = worse for running).
    """
    penalty = 0.0
    highway = edge_tags.get("highway", "")

    # -- Node-level penalties (signals / stop signs at either end) ----------
    for ntags in (node_u_tags, node_v_tags):
        if ntags.get("highway") == "traffic_signals":
            penalty += PENALTIES["traffic_signals"]
        elif ntags.get("highway") == "stop":
            penalty += PENALTIES["stop"]

    # -- Crossing a major road at an intersection ---------------------------
    if highway in {"primary", "primary_link"}:
        penalty += PENALTIES["crossing_primary"]
    elif highway in {"secondary", "secondary_link"}:
        penalty += PENALTIES["crossing_secondary"]

    # -- Sidewalk / speed penalties -----------------------------------------
    sidewalk = edge_tags.get("sidewalk", "")
    if sidewalk == "no":
        penalty += PENALTIES["no_sidewalk"]

    speed = _parse_speed(edge_tags.get("maxspeed"))
    if speed is not None and speed > 35:
        penalty += PENALTIES["high_speed"]

    # -- Bonuses for runner-friendly segments --------------------------------
    if highway == "residential":
        penalty += PENALTIES["residential_bonus"]
    if highway in ("path", "footway", "cycleway", "track", "pedestrian"):
        penalty += PENALTIES["path_bonus"]

    return max(penalty, 0.0)


def compute_edge_cost(length_m: float, penalty: float) -> float:
    """Weighted cost: distance scaled by interruption penalty."""
    return length_m * (1.0 + penalty / 100.0)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two lat/lon points."""
    R = 6_371_000  # Earth radius in metres
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class StreetGraph:
    """NetworkX-backed street graph with interruption costs on every edge."""

    def __init__(self) -> None:
        self.G = nx.Graph()

    # -- Building the graph -------------------------------------------------

    def add_node(self, node: Node) -> None:
        self.G.add_node(node.id, lat=node.lat, lon=node.lon, tags=node.tags)

    def add_edge(self, edge: Edge) -> None:
        self.G.add_edge(
            edge.u, edge.v,
            length_m=edge.length_m,
            penalty=edge.penalty,
            cost=edge.cost,
            tags=edge.tags,
        )

    def add_edge_from_nodes(self, u_id: int | str, v_id: int | str,
                            edge_tags: dict[str, Any] | None = None) -> None:
        """Compute distance, penalty, and cost then add the edge."""
        edge_tags = edge_tags or {}
        u_data = self.G.nodes[u_id]
        v_data = self.G.nodes[v_id]
        length = haversine(u_data["lat"], u_data["lon"],
                           v_data["lat"], v_data["lon"])
        penalty = compute_edge_penalty(
            edge_tags,
            u_data.get("tags", {}),
            v_data.get("tags", {}),
        )
        cost = compute_edge_cost(length, penalty)
        self.add_edge(Edge(u=u_id, v=v_id, length_m=length,
                           tags=edge_tags, penalty=penalty, cost=cost))

    # -- Queries ------------------------------------------------------------

    def nearest_node(self, lat: float, lon: float) -> int | str:
        """Return the node closest to the given lat/lon."""
        best, best_dist = None, float("inf")
        for nid, data in self.G.nodes(data=True):
            d = haversine(lat, lon, data["lat"], data["lon"])
            if d < best_dist:
                best, best_dist = nid, d
        if best is None:
            raise ValueError("Graph has no nodes")
        return best

    @property
    def node_count(self) -> int:
        return self.G.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.G.number_of_edges()
