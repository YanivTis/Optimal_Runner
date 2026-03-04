"""FastAPI server — the REST interface for the route planner."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .osm import load_graph_around
from .routes import plan_loop, plan_out_and_back, plan_point_to_point

app = FastAPI(title="Optimal Runner", version="0.1.0")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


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
):
    """Plan a running route and return GeoJSON-ish response."""
    target_m = distance_km * 1000

    # Scale fetch radius to at least half the target distance
    fetch_radius = max(radius_m, int(target_m * 0.6))

    try:
        graph = load_graph_around(lat, lon, radius_m=fetch_radius)
    except Exception as exc:
        raise HTTPException(502, f"Failed to load map data: {exc}")

    if graph.node_count == 0:
        raise HTTPException(404, "No runnable streets found in this area")

    try:
        if mode == "loop":
            route = plan_loop(graph, lat, lon, target_m)
        elif mode == "out_and_back":
            route = plan_out_and_back(graph, lat, lon, target_m)
        elif mode == "point_to_point":
            if end_lat is None or end_lon is None:
                raise HTTPException(400, "end_lat and end_lon required for point_to_point mode")
            route = plan_point_to_point(graph, lat, lon, end_lat, end_lon)
        else:
            raise HTTPException(400, f"Unknown mode: {mode}")
    except ValueError as exc:
        raise HTTPException(404, str(exc))

    return {
        "mode": route.mode,
        "distance_km": round(route.total_distance_m / 1000, 2),
        "distance_mi": round(route.total_distance_m / 1609.34, 2),
        "cost": round(route.total_cost, 1),
        "coordinates": [[c[0], c[1]] for c in route.coords],
        "num_waypoints": len(route.nodes),
    }


def main():
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("optimal_runner.server:app", host="0.0.0.0", port=port, reload=True)


if __name__ == "__main__":
    main()
