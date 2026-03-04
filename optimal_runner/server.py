"""FastAPI server — the REST interface for the route planner."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .osm import load_graph_around
from .routes import plan_loop, plan_out_and_back, plan_point_to_point
from .traffic import TrafficModel, simulate_traffic_data
from .simulation import simulate_run, find_best_departure

app = FastAPI(title="Optimal Runner", version="0.2.0")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory traffic model (populated per-request from graph data)
MODEL_CACHE_DIR = Path(os.environ.get("OPTIMAL_RUNNER_DATA", "~/.optimal_runner")).expanduser()


def _get_or_build_traffic_model(graph, lat: float, lon: float) -> TrafficModel:
    """Load cached traffic model or build one from simulated data."""
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Cache key based on rounded location (0.01 degree ~ 1km grid)
    key = f"{lat:.2f}_{lon:.2f}"
    cache_path = MODEL_CACHE_DIR / f"traffic_{key}.json"

    if cache_path.exists():
        try:
            return TrafficModel.load(cache_path)
        except Exception:
            pass

    # Build from graph edges
    edges = []
    for u, v, edata in graph.G.edges(data=True):
        edges.append({
            "u": u, "v": v,
            "highway": edata.get("tags", {}).get("highway", "residential"),
        })
    model = simulate_traffic_data(edges)
    try:
        model.save(cache_path)
    except Exception:
        pass
    return model


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text()


@app.get("/api/route")
def get_route(
    lat: float = Query(..., description="Start latitude"),
    lon: float = Query(..., description="Start longitude"),
    distance_km: float = Query(5.0, description="Target distance in km"),
    mode: str = Query("loop", description="Route mode: loop, out_and_back, point_to_point"),
    end_lat: float | None = Query(None, description="End latitude (point_to_point only)"),
    end_lon: float | None = Query(None, description="End longitude (point_to_point only)"),
    radius_m: int = Query(2000, description="Map data radius in metres"),
    departure_hour: int | None = Query(None, description="Departure hour 0-23 (enables traffic model)"),
    is_weekend: bool = Query(False, description="Weekend flag for traffic model"),
):
    """Plan a running route and return GeoJSON-ish response."""
    target_m = distance_km * 1000
    fetch_radius = max(radius_m, int(target_m * 0.6))

    try:
        graph = load_graph_around(lat, lon, radius_m=fetch_radius)
    except Exception as exc:
        raise HTTPException(502, f"Failed to load map data: {exc}")

    if graph.node_count == 0:
        raise HTTPException(404, "No runnable streets found in this area")

    # Build traffic model if departure time specified
    traffic_model = None
    start_hour = 7
    if departure_hour is not None:
        start_hour = departure_hour
        traffic_model = _get_or_build_traffic_model(graph, lat, lon)

    traffic_kw = dict(traffic_model=traffic_model, start_hour=start_hour,
                      is_weekend=is_weekend)

    try:
        if mode == "loop":
            route = plan_loop(graph, lat, lon, target_m, **traffic_kw)
        elif mode == "out_and_back":
            route = plan_out_and_back(graph, lat, lon, target_m, **traffic_kw)
        elif mode == "point_to_point":
            if end_lat is None or end_lon is None:
                raise HTTPException(400, "end_lat and end_lon required for point_to_point mode")
            route = plan_point_to_point(graph, lat, lon, end_lat, end_lon,
                                        **traffic_kw)
        else:
            raise HTTPException(400, f"Unknown mode: {mode}")
    except ValueError as exc:
        raise HTTPException(404, str(exc))

    response = {
        "mode": route.mode,
        "distance_km": round(route.total_distance_m / 1000, 2),
        "distance_mi": round(route.total_distance_m / 1609.34, 2),
        "cost": round(route.total_cost, 1),
        "coordinates": [[c[0], c[1]] for c in route.coords],
        "num_waypoints": len(route.nodes),
    }

    # If traffic-aware, run simulation and include traffic insights
    if traffic_model is not None:
        sim = simulate_run(graph, route.nodes, traffic_model,
                           start_hour=start_hour, is_weekend=is_weekend)
        best_times = find_best_departure(graph, route.nodes, traffic_model,
                                         is_weekend=is_weekend)
        response["traffic"] = {
            "departure": f"{start_hour}:00",
            "avg_intensity": round(sim.avg_traffic_intensity, 3),
            "peak_intensity": round(sim.peak_traffic_intensity, 3),
            "peak_location": sim.peak_traffic_location,
            "traffic_penalty": round(sim.total_traffic_penalty, 1),
            "static_penalty": round(sim.total_static_penalty, 1),
            "combined_penalty": round(sim.total_combined_penalty, 1),
            "est_time_minutes": round(sim.total_time_minutes, 1),
            "best_departure_times": best_times[:3],
        }

    return response


def main():
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("optimal_runner.server:app", host="0.0.0.0", port=port, reload=True)


if __name__ == "__main__":
    main()
