# Optimal Runner - Least-Interrupted Running Route Planner

Find the smoothest running routes in your neighborhood — no stoplights, no busy intersections, just uninterrupted miles.

## How It Works

1. **Pull map data** from OpenStreetMap for your area
2. **Score every street segment** for interruption risk (traffic signals, stop signs, major road crossings, highway proximity)
3. **Route with A\*** using a custom cost function that penalizes interruptions, not just distance
4. **Generate loops** — circular or out-and-back routes for a target distance

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌────────────────┐
│  OSM Data   │────▶│  Graph Model │────▶│  A* Router     │
│  (Overpass) │     │  (NetworkX)  │     │  (custom cost)  │
└─────────────┘     └──────────────┘     └────────────────┘
                                                │
                                          ┌─────▼─────┐
                                          │ Route API  │
                                          │ (FastAPI)  │
                                          └─────┬─────┘
                                                │
                                          ┌─────▼─────┐
                                          │  Mobile UI │
                                          │  (PWA)     │
                                          └───────────┘
```

## Interruption Cost Model

Each edge (street segment) gets a **penalty score** based on:

| Factor                  | Penalty | Source                     |
|-------------------------|---------|----------------------------|
| Traffic signal crossing | +50     | OSM `highway=traffic_signals` |
| Stop sign               | +20     | OSM `highway=stop`           |
| Crossing a primary road | +40     | OSM `highway=primary`        |
| Crossing a secondary road | +25   | OSM `highway=secondary`      |
| No sidewalk             | +15     | OSM `sidewalk=no`            |
| High speed limit (>35mph) | +30   | OSM `maxspeed`               |
| Residential street      | -5      | OSM `highway=residential`    |
| Path/trail              | -10     | OSM `highway=path/cycleway`  |

**Total edge cost** = `distance * (1 + penalty_sum / 100)`

This makes A\* naturally prefer quiet residential streets and trails over busy roads.

## Route Modes

- **Loop**: Circular route returning to start for a target distance
- **Out-and-back**: Run to a point and return the same way
- **Point-to-point**: Least-interrupted route between two locations

## Roadmap

- [x] Core graph model with interruption scoring
- [x] A* pathfinding with custom cost function
- [x] Loop/out-and-back route generation
- [x] OpenStreetMap data loading via Overpass API
- [x] FastAPI server with REST endpoints
- [x] Mobile-friendly PWA frontend
- [ ] Voice turn-by-turn directions (stretch goal)
- [ ] Watch integration — Garmin/Apple Watch (stretch goal)
- [ ] Elevation-aware routing (stretch goal)
- [ ] "Runner heat map" community layer (stretch goal)

## Quick Start

```bash
pip install -r requirements.txt
python -m optimal_runner.server
# Open http://localhost:8000 on your phone
```

## Tech Stack

- **Python 3.11+** — core logic
- **NetworkX** — graph model
- **OSMnx / Overpass API** — map data
- **FastAPI** — lightweight API server
- **Leaflet.js** — map rendering (PWA)
