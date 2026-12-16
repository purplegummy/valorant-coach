"""Order-independent summaries of located friendlies. Distances use normalized map units."""

from math import dist
from statistics import mean, median

from .clip_events import inside


def summarize_positions(row, polygons, sites):
    allies = sorted(row.teammate_xy or ())
    located = ([row.xy] if row.xy is not None else []) + allies
    counts = {name: sum(inside(pt, shape) for pt in located) for name, shape in polygons.items()}
    # Counts are lower bounds wherever a friendly is unlocated.
    neighbors = [
        min(dist(a, b) for j, b in enumerate(located) if i != j)
        for i, a in enumerate(located)
        if len(located) > 1
    ]
    centers = [
        (mean(p[0] for p in poly), mean(p[1] for p in poly))
        for name, poly in polygons.items()
        if name in sites
    ]
    distances = [min(dist(p, c) for c in centers) for p in located] if centers else []
    return dict(
        located_friendly_counts=counts if located and polygons else None,
        occupied_friendly_areas=sum(n > 0 for n in counts.values())
        if located and polygons
        else None,
        located_friendlies=len(located),
        median_nearest_friendly=median(neighbors) if neighbors else None,
        max_nearest_friendly=max(neighbors, default=None),
        pov_nearest_site=distances[0] if row.xy is not None and distances else None,
        team_nearest_site_min=min(distances, default=None),
        team_nearest_site_mean=mean(distances) if distances else None,
    )


def utility_by_type(row, groups):
    agent = row.actor.split(" ", 1)[1]
    result = {}
    for kind, slots in groups.get(agent, {}).items():
        values = [row.charges.get(slot) for slot in slots]
        result[kind] = sum(values) if values and None not in values else None
    return result or None
