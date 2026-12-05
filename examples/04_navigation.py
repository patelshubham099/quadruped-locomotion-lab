"""Plan with A* on an occupancy grid and follow the path with pure pursuit."""

from quadlab.scenarios import metrics, navigate, plan_navigation

grid, raw, path = plan_navigation()
print(f"A*: {len(raw)} grid cells -> {len(path)} densified waypoints, map {grid.occ.shape}")
res = navigate()
m = metrics(res)
print(f"goal reached at {m['reached_time']} s, final error {m['final_error']:.3f} m, fell: {m['fallen']}")
