"""Tests for the graph model and scoring."""

import math

from optimal_runner.graph import (
    Edge,
    Node,
    StreetGraph,
    compute_edge_cost,
    compute_edge_penalty,
    haversine,
)


def test_haversine_zero():
    assert haversine(0, 0, 0, 0) == 0.0


def test_haversine_known():
    # SF to LA ≈ 559 km
    d = haversine(37.7749, -122.4194, 34.0522, -118.2437)
    assert 550_000 < d < 570_000


def test_penalty_traffic_signal():
    p = compute_edge_penalty(
        {"highway": "residential"},
        {"highway": "traffic_signals"},
        {},
    )
    assert p >= 45  # signal (50) + residential bonus (-5)


def test_penalty_quiet_path():
    p = compute_edge_penalty(
        {"highway": "path"},
        {},
        {},
    )
    assert p == 0  # bonus clamps to 0


def test_penalty_high_speed():
    p = compute_edge_penalty(
        {"highway": "residential", "maxspeed": "45 mph"},
        {},
        {},
    )
    assert p >= 25  # high speed (30) + residential bonus (-5)


def test_edge_cost():
    assert compute_edge_cost(100, 0) == 100.0
    assert compute_edge_cost(100, 50) == 150.0


def test_street_graph_build():
    g = StreetGraph()
    g.add_node(Node(1, 37.77, -122.42))
    g.add_node(Node(2, 37.78, -122.42))
    g.add_edge_from_nodes(1, 2, {"highway": "residential"})
    assert g.node_count == 2
    assert g.edge_count == 1


def test_nearest_node():
    g = StreetGraph()
    g.add_node(Node(1, 37.77, -122.42))
    g.add_node(Node(2, 37.78, -122.42))
    assert g.nearest_node(37.771, -122.42) == 1
    assert g.nearest_node(37.779, -122.42) == 2
