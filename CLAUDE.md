# CLAUDE.md — Optimal Runner

## Project Overview

Optimal Runner is a least-interrupted running route planner. It finds the smoothest running routes by minimizing interruptions (traffic signals, stop signs, busy road crossings) using A* pathfinding with a custom interruption-based cost function over OpenStreetMap data.

**Stack:** Python 3.11+ / FastAPI / NetworkX / Leaflet.js PWA

## Quick Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server (http://localhost:8000)
python -m optimal_runner

# Run all tests
pytest

# Run a single test file
pytest tests/test_graph.py

# Run with verbose output
pytest -v
```

## Repository Structure

```
optimal_runner/          # Main Python package
  __init__.py            # Package metadata (version)
  __main__.py            # Entry point — runs uvicorn server
  graph.py               # Core data structures: Node, Edge, StreetGraph, penalty scoring
  osm.py                 # OpenStreetMap data loading via Overpass API
  router.py              # A* pathfinding and distance-limited expansion
  routes.py              # Route generators: point-to-point, out-and-back, loop
  traffic.py             # Time-aware traffic model with per-edge profiles
  simulation.py          # Route simulation engine and best-departure finder
  server.py              # FastAPI REST API (/api/route)
  static/index.html      # Mobile PWA frontend (Leaflet.js map)
tests/
  test_graph.py          # Graph model, penalties, haversine distance
  test_router.py         # A* pathfinding correctness
  test_routes.py         # Route generation (point-to-point, out-and-back, loop)
  test_traffic.py        # Traffic model, simulation, time-aware routing
requirements.txt         # pip dependencies (minimum versions)
```

## Architecture

**Data flow:** OSM (Overpass API) → `osm.py` builds `StreetGraph` → `router.py` runs A* → `routes.py` generates route → `simulation.py` simulates run with traffic → `server.py` returns JSON to frontend.

### Key modules

- **graph.py** — `Node`, `Edge`, `StreetGraph` dataclasses. Edge cost formula: `distance_m * (1.0 + penalty_sum / 100.0)`. Eight configurable penalty types (traffic signals +50, stop signs +20, crossing major roads, high speed, no sidewalk) and bonuses (residential -5, paths -10).
- **router.py** — `astar()` with straight-line distance heuristic. `astar_distance_limited()` for Dijkstra-like reachability used by loop/out-and-back generators.
- **routes.py** — `plan_loop()` picks candidate waypoints by compass bearing, tries pairs 60-180 degrees apart, returns closest match to target distance. `plan_out_and_back()` finds farthest reachable point at half target distance.
- **traffic.py** — `TrafficModel` stores per-edge hourly profiles for weekday/weekend. Predictions return intensity 0.0-1.0, penalties 0-50. Uses exponential moving average for learning.
- **simulation.py** — `simulate_run()` advances a virtual runner through the path with time-aware traffic. `find_best_departure()` ranks departure times by total penalty.
- **server.py** — Single endpoint `GET /api/route` with params: `lat`, `lon`, `distance_km`, `mode` (loop/out_and_back/point_to_point). Traffic models cached per location grid at `~/.optimal_runner/`.

## Code Conventions

- **Type hints everywhere** — Use Python 3.10+ union syntax (`int | None`, not `Optional[int]`)
- **Dataclasses** for data structures — `@dataclass` with `field(default_factory=...)` for mutable defaults
- **Naming:** PascalCase classes, snake_case functions, UPPER_SNAKE_CASE constants, leading underscore for private functions
- **Imports:** `from __future__ import annotations` at top of modules; relative imports within package (`from .graph import Node`)
- **Docstrings** on all public functions
- **Section dividers** — `# ---` comment lines to separate logical groups
- **No external linter/formatter configured** — Follow existing style consistently

## Testing Conventions

- **Framework:** pytest with no extra configuration
- Tests use small synthetic graphs (3x3 and 5x5 grids) built by helper functions like `_make_grid()`
- Test names: `test_<what_is_tested>` as standalone functions (no classes for graph/router/routes tests; `TestTrafficModel`, `TestSimulation`, `TestTrafficAwareRouting` classes in test_traffic.py)
- Assert on: paths exist, distances > 0, penalties correct, clock advancement, route modes
- All tests run offline — no network calls (synthetic data only)

## API

**`GET /api/route`** — Main routing endpoint

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| lat | float | yes | — | Start latitude |
| lon | float | yes | — | Start longitude |
| distance_km | float | yes | — | Target distance |
| mode | string | no | loop | loop / out_and_back / point_to_point |
| end_lat | float | no | — | End latitude (point_to_point only) |
| end_lon | float | no | — | End longitude (point_to_point only) |
| radius_m | int | no | 2000 | Graph loading radius |
| departure_hour | int | no | — | Hour (0-23) for traffic-aware routing |
| is_weekend | bool | no | false | Weekend traffic patterns |

Returns JSON with `distance_m`, `cost`, `coordinates`, `waypoints`, and optional `traffic_analysis`.

## Dependencies

Core runtime: `networkx`, `osmnx`, `fastapi`, `uvicorn`, `requests`, `geopy`, `numpy`

Frontend: Leaflet.js 1.9.4 + OpenStreetMap tiles (loaded via CDN in `static/index.html`)

No build tools, Docker, or CI pipeline configured.
