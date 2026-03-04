"""Tests for high-level route generators."""

from optimal_runner.graph import Node, StreetGraph
from optimal_runner.routes import plan_loop, plan_out_and_back, plan_point_to_point


def _make_neighborhood() -> StreetGraph:
    """Build a larger grid simulating a small neighborhood.

    5x5 grid, all residential, no signals.
    """
    g = StreetGraph()
    base_lat, base_lon = 37.780, -122.420
    step = 0.002  # ~220m between nodes

    nid = 0
    grid = {}
    for r in range(5):
        for c in range(5):
            nid += 1
            lat = base_lat + r * step
            lon = base_lon + c * step
            g.add_node(Node(nid, lat, lon))
            grid[(r, c)] = nid

    for r in range(5):
        for c in range(5):
            if c + 1 < 5:
                g.add_edge_from_nodes(grid[(r, c)], grid[(r, c + 1)],
                                      {"highway": "residential"})
            if r + 1 < 5:
                g.add_edge_from_nodes(grid[(r, c)], grid[(r + 1, c)],
                                      {"highway": "residential"})
    return g


def test_point_to_point():
    g = _make_neighborhood()
    route = plan_point_to_point(g, 37.780, -122.420, 37.788, -122.412)
    assert route.mode == "point_to_point"
    assert route.total_distance_m > 0
    assert len(route.coords) >= 2


def test_out_and_back():
    g = _make_neighborhood()
    route = plan_out_and_back(g, 37.784, -122.416, 2000)
    assert route.mode == "out_and_back"
    assert route.total_distance_m > 0
    # Should start and end at the same node
    assert route.nodes[0] == route.nodes[-1]


def test_loop():
    g = _make_neighborhood()
    route = plan_loop(g, 37.784, -122.416, 3000)
    assert route.mode in ("loop", "out_and_back")  # may fallback
    assert route.total_distance_m > 0
    assert len(route.coords) >= 3
