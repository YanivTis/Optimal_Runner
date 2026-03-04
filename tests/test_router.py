"""Tests for A* routing."""

from optimal_runner.graph import Node, StreetGraph
from optimal_runner.router import astar, astar_distance_limited


def _make_grid() -> StreetGraph:
    """Build a small 3x3 grid graph for testing.

    Nodes:
        1--2--3
        |  |  |
        4--5--6
        |  |  |
        7--8--9

    All residential except edge 2-5 has a traffic signal at node 5.
    """
    g = StreetGraph()
    positions = {
        1: (37.780, -122.420),
        2: (37.780, -122.418),
        3: (37.780, -122.416),
        4: (37.778, -122.420),
        5: (37.778, -122.418),
        6: (37.778, -122.416),
        7: (37.776, -122.420),
        8: (37.776, -122.418),
        9: (37.776, -122.416),
    }
    for nid, (lat, lon) in positions.items():
        tags = {"highway": "traffic_signals"} if nid == 5 else {}
        g.add_node(Node(nid, lat, lon, tags=tags))

    edges = [
        (1, 2), (2, 3), (4, 5), (5, 6),
        (7, 8), (8, 9), (1, 4), (2, 5),
        (3, 6), (4, 7), (5, 8), (6, 9),
    ]
    for u, v in edges:
        g.add_edge_from_nodes(u, v, {"highway": "residential"})
    return g


def test_astar_direct():
    g = _make_grid()
    path, cost, dist = astar(g, 1, 9)
    assert path[0] == 1
    assert path[-1] == 9
    assert dist > 0


def test_astar_avoids_signal():
    """A* should prefer routes that avoid node 5 (traffic signal)."""
    g = _make_grid()
    path, _, _ = astar(g, 1, 9)
    # With default penalties, routing through node 5 should be more costly.
    # The optimal path should avoid 5 (go 1->4->7->8->9 or 1->2->3->6->9).
    # Either is fine as long as 5 is not in it.
    assert 5 not in path


def test_distance_limited():
    g = _make_grid()
    results = astar_distance_limited(g, 1, 1000)
    assert 1 in results  # start is always reachable
    assert results[1][2] == 0.0  # distance to self is 0
