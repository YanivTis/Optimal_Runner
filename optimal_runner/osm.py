"""Load real-world street data from OpenStreetMap via the Overpass API."""

from __future__ import annotations

import requests

from .graph import Node, StreetGraph, compute_edge_cost, compute_edge_penalty, haversine

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Highway types suitable for running
RUNNABLE_HIGHWAYS = {
    "residential", "living_street", "pedestrian", "footway", "path",
    "cycleway", "track", "unclassified", "tertiary", "tertiary_link",
    "secondary", "secondary_link", "primary", "primary_link", "service",
}


def load_graph_around(lat: float, lon: float, radius_m: int = 2000) -> StreetGraph:
    """Fetch OSM data in a circle and build a StreetGraph.

    Args:
        lat, lon: Centre point.
        radius_m: Search radius in metres (default 2 km).
    """
    highway_filter = "|".join(RUNNABLE_HIGHWAYS)
    query = f"""
    [out:json][timeout:30];
    (
      way["highway"~"^({highway_filter})$"](around:{radius_m},{lat},{lon});
    );
    out body;
    >;
    out skel qt;
    """

    resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    return _build_graph(data)


def load_graph_bbox(south: float, west: float,
                    north: float, east: float) -> StreetGraph:
    """Fetch OSM data in a bounding box and build a StreetGraph."""
    highway_filter = "|".join(RUNNABLE_HIGHWAYS)
    query = f"""
    [out:json][timeout:30];
    (
      way["highway"~"^({highway_filter})$"]({south},{west},{north},{east});
    );
    out body;
    >;
    out skel qt;
    """

    resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    return _build_graph(data)


def _build_graph(data: dict) -> StreetGraph:
    """Parse Overpass JSON response into a StreetGraph."""
    graph = StreetGraph()

    # First pass: collect all nodes
    node_meta: dict[int, dict] = {}
    for el in data.get("elements", []):
        if el["type"] == "node":
            tags = el.get("tags", {})
            node_meta[el["id"]] = {"lat": el["lat"], "lon": el["lon"], "tags": tags}
            graph.add_node(Node(id=el["id"], lat=el["lat"], lon=el["lon"], tags=tags))

    # Second pass: add edges from ways
    for el in data.get("elements", []):
        if el["type"] != "way":
            continue
        way_tags = el.get("tags", {})
        nodes = el.get("nodes", [])

        for i in range(len(nodes) - 1):
            u, v = nodes[i], nodes[i + 1]
            if u not in node_meta or v not in node_meta:
                continue

            u_info = node_meta[u]
            v_info = node_meta[v]
            length = haversine(u_info["lat"], u_info["lon"],
                               v_info["lat"], v_info["lon"])
            penalty = compute_edge_penalty(way_tags, u_info["tags"], v_info["tags"])
            cost = compute_edge_cost(length, penalty)

            from .graph import Edge
            graph.add_edge(Edge(
                u=u, v=v,
                length_m=length,
                tags=way_tags,
                penalty=penalty,
                cost=cost,
            ))

    return graph
