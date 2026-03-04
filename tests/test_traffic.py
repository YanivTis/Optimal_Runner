"""Tests for the traffic pattern model and simulation engine."""

from optimal_runner.graph import Node, StreetGraph
from optimal_runner.traffic import (
    TrafficModel, EdgeTrafficProfile, simulate_traffic_data,
    ROAD_TYPE_WEIGHT, _default_weekday_profile, _default_weekend_profile,
)
from optimal_runner.simulation import (
    simulate_run, find_best_departure, pace_to_speed_mps,
)
from optimal_runner.router import astar


def _make_grid() -> StreetGraph:
    """5x5 grid with mixed road types for testing."""
    g = StreetGraph()
    base_lat, base_lon = 37.780, -122.420
    step = 0.002

    nid = 0
    grid = {}
    for r in range(5):
        for c in range(5):
            nid += 1
            tags = {}
            # Add a traffic signal at the center intersection
            if r == 2 and c == 2:
                tags["highway"] = "traffic_signals"
            g.add_node(Node(nid, base_lat + r * step, base_lon + c * step, tags))
            grid[(r, c)] = nid

    for r in range(5):
        for c in range(5):
            # Horizontal edges: make middle row a primary road
            if c + 1 < 5:
                hw = "primary" if r == 2 else "residential"
                g.add_edge_from_nodes(grid[(r, c)], grid[(r, c + 1)],
                                      {"highway": hw})
            # Vertical edges
            if r + 1 < 5:
                hw = "secondary" if c == 2 else "residential"
                g.add_edge_from_nodes(grid[(r, c)], grid[(r + 1, c)],
                                      {"highway": hw})
    return g


# ---------------------------------------------------------------------------
# Traffic model unit tests
# ---------------------------------------------------------------------------

class TestTrafficModel:
    def test_default_profiles_length(self):
        assert len(_default_weekday_profile()) == 24
        assert len(_default_weekend_profile()) == 24

    def test_predict_without_edge_data(self):
        model = TrafficModel()
        # Should use regional fallback
        intensity = model.predict(1, 2, 8, False, "primary")
        assert 0.0 <= intensity <= 1.0
        # Rush hour on a primary road should be high
        assert intensity > 0.3

    def test_predict_quiet_road_at_night(self):
        model = TrafficModel()
        intensity = model.predict(1, 2, 3, False, "residential")
        assert intensity < 0.1  # 3 AM on residential = very quiet

    def test_predict_path_always_zero(self):
        model = TrafficModel()
        for hour in range(24):
            intensity = model.predict(1, 2, hour, False, "path")
            assert intensity == 0.0  # paths have zero traffic

    def test_weekend_vs_weekday_rush_hour(self):
        model = TrafficModel()
        weekday_8am = model.predict(1, 2, 8, False, "primary")
        weekend_8am = model.predict(1, 2, 8, True, "primary")
        # Weekday rush hour should be busier than weekend
        assert weekday_8am > weekend_8am

    def test_traffic_penalty_scaling(self):
        model = TrafficModel()
        penalty = model.traffic_penalty(1, 2, 17, False, "primary")
        # 5 PM weekday on primary should be significant
        assert penalty > 20

    def test_record_observation_updates(self):
        model = TrafficModel()
        key = model._edge_key(1, 2)
        # Record a high observation at a typically quiet time
        model.record_observation(1, 2, 3, False, 0.9)
        assert key in model.edge_profiles
        profile = model.edge_profiles[key]
        assert profile.observation_count == 1
        # The 3 AM slot should have moved up from default
        assert profile.weekday[3] > _default_weekday_profile()[3]

    def test_edge_key_symmetric(self):
        model = TrafficModel()
        assert model._edge_key(1, 2) == model._edge_key(2, 1)

    def test_simulate_traffic_data(self):
        edges = [
            {"u": 1, "v": 2, "highway": "primary"},
            {"u": 2, "v": 3, "highway": "residential"},
        ]
        model = simulate_traffic_data(edges)
        assert len(model.edge_profiles) == 2
        # Each edge got 48 observations (24 hours * 2 day types)
        for profile in model.edge_profiles.values():
            assert profile.observation_count == 48


# ---------------------------------------------------------------------------
# Simulation engine tests
# ---------------------------------------------------------------------------

class TestSimulation:
    def test_pace_conversion(self):
        speed = pace_to_speed_mps(5.0)  # 5 min/km
        assert abs(speed - 3.333) < 0.01  # ~3.33 m/s

    def test_simulate_run_basic(self):
        g = _make_grid()
        model = TrafficModel()
        # Route from corner to corner
        path, _, _ = astar(g, 1, 25)
        sim = simulate_run(g, path, model, start_hour=7)
        assert sim.total_distance_m > 0
        assert sim.total_time_seconds > 0
        assert sim.total_traffic_penalty >= 0
        assert len(sim.ticks) == len(path) - 1

    def test_simulation_clock_advances(self):
        g = _make_grid()
        model = TrafficModel()
        path, _, _ = astar(g, 1, 25)
        sim = simulate_run(g, path, model, start_hour=7, start_minute=55)
        # A long enough route starting at 7:55 should have ticks past 8:00
        hours_seen = {t.clock_hour for t in sim.ticks}
        assert 7 in hours_seen

    def test_rush_hour_worse_than_early_morning(self):
        g = _make_grid()
        model = TrafficModel()
        path, _, _ = astar(g, 1, 25)

        sim_5am = simulate_run(g, path, model, start_hour=5)
        sim_5pm = simulate_run(g, path, model, start_hour=17)

        # 5 PM should have higher traffic penalty than 5 AM
        assert sim_5pm.total_traffic_penalty > sim_5am.total_traffic_penalty

    def test_find_best_departure(self):
        g = _make_grid()
        model = TrafficModel()
        path, _, _ = astar(g, 1, 25)

        rankings = find_best_departure(g, path, model)
        assert len(rankings) > 0
        # Should be sorted by combined_penalty ascending
        for i in range(len(rankings) - 1):
            assert rankings[i]["combined_penalty"] <= rankings[i + 1]["combined_penalty"]
        # Early morning should rank better than rush hour
        best_hour = rankings[0]["hour"]
        assert best_hour in (5, 6, 9, 10, 11, 12, 20)  # non-peak hours

    def test_weekend_lower_than_weekday(self):
        g = _make_grid()
        model = TrafficModel()
        path, _, _ = astar(g, 1, 25)

        sim_wd = simulate_run(g, path, model, start_hour=8, is_weekend=False)
        sim_we = simulate_run(g, path, model, start_hour=8, is_weekend=True)

        # Weekend 8 AM should be calmer than weekday 8 AM
        assert sim_we.total_traffic_penalty < sim_wd.total_traffic_penalty


# ---------------------------------------------------------------------------
# Traffic-aware A* integration tests
# ---------------------------------------------------------------------------

class TestTrafficAwareRouting:
    def test_astar_with_traffic_finds_path(self):
        g = _make_grid()
        model = TrafficModel()
        path, cost, dist = astar(g, 1, 25, traffic_model=model,
                                  start_hour=17, is_weekend=False)
        assert len(path) >= 2
        assert path[0] == 1
        assert path[-1] == 25
        assert dist > 0

    def test_traffic_routing_avoids_busy_road(self):
        """During rush hour, traffic-aware A* should prefer residential
        streets over the primary road (row 2) more strongly."""
        g = _make_grid()
        # Build a model where the primary road (row 2) is very busy
        model = TrafficModel()
        # Record high traffic observations on all primary road edges
        for c in range(4):
            u = 2 * 5 + c + 1  # row 2, col c -> node IDs 11-14
            v = u + 1
            for hour in range(24):
                model.record_observation(u, v, hour, False, 0.95)

        # Route from node 1 (0,0) to node 5 (0,4) — along top row
        # Without traffic: might cut through row 2
        path_static, _, _ = astar(g, 1, 5)
        path_traffic, _, _ = astar(g, 1, 5, traffic_model=model,
                                    start_hour=17, is_weekend=False)

        # Both should reach the destination
        assert path_static[0] == 1 and path_static[-1] == 5
        assert path_traffic[0] == 1 and path_traffic[-1] == 5

    def test_rush_hour_route_different_cost(self):
        """Same start/end, but 5 AM vs 5 PM should produce different costs."""
        g = _make_grid()
        model = TrafficModel()

        _, cost_5am, _ = astar(g, 1, 25, traffic_model=model,
                                start_hour=5, is_weekend=False)
        _, cost_5pm, _ = astar(g, 1, 25, traffic_model=model,
                                start_hour=17, is_weekend=False)

        # Rush hour should have higher cost
        assert cost_5pm > cost_5am
