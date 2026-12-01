"""Four Hanan line families and their exact pairwise intersections (millimetres)."""

from itertools import combinations
from time import perf_counter

import numpy as np
import shapely

from .variants import GraphVariantResult, hannan_axes


def build_octilinear_variant(*, template, terminals, shaft_extraction, machine_access_points,
                             allowed_region, node_region, machine_polygon, wall_polys, wall_thickness_mm):
    started = perf_counter()
    xs, ys, required = hannan_axes(template, terminals, shaft_extraction, machine_access_points)
    seeds = template["seeds"] | {(round(x), round(y)) for x, y in required}
    # Preserve the scaffold and the paired seeds, including close seed coordinates
    # merged by the rectilinear builder. Only paired seeds define diagonal lines.
    xs = sorted(set(xs) | {x for x, _ in seeds})
    ys = sorted(set(ys) | {y for _, y in seeds})
    families = [
        (1, 0, xs), (0, 1, ys),
        (1, -1, sorted({x - y for x, y in seeds})),
        (1, 1, sorted({x + y for x, y in seeds})),
    ]
    axes_ms = (perf_counter() - started) * 1000
    intersections = []
    for (a, b, offsets), (c, d, others) in combinations(families, 2):
        # Solve ax+by=k, cx+dy=l. The determinant is +/-1 or +/-2, so integer
        # input produces exact whole- or half-millimetre coordinates.
        k, l = np.meshgrid(offsets, others)
        det = a * d - b * c
        xy = np.column_stack((((d * k - b * l) / det).ravel(), ((a * l - c * k) / det).ravel()))
        inside = shapely.contains_xy(node_region, xy[:, 0], xy[:, 1])
        intersections.append(xy[inside])
    nodes = np.unique(np.concatenate(intersections), axis=0)
    if machine_polygon is not None:
        nodes = nodes[~shapely.contains_xy(machine_polygon, nodes[:, 0], nodes[:, 1])]
    nodes_ms = (perf_counter() - started) * 1000 - axes_ms

    free = allowed_region if machine_polygon is None else allowed_region.difference(machine_polygon)
    edges = []
    for a, b, offsets in families:
        keys = a * nodes[:, 0] + b * nodes[:, 1]
        indices = np.flatnonzero(np.isin(keys, offsets))
        along = nodes[:, 1] if b == 0 else nodes[:, 0]
        order = indices[np.lexsort((along[indices], keys[indices]))]
        u, v = order[:-1], order[1:]
        consecutive = keys[u] == keys[v]
        u, v = u[consecutive], v[consecutive]
        lines = shapely.linestrings(nodes[np.column_stack((u, v))])
        valid = shapely.covers(free, lines)
        for wall in wall_polys:
            hit = np.flatnonzero(valid & shapely.intersects(wall, lines))
            valid[hit] &= shapely.length(shapely.intersection(lines[hit], wall)) <= wall_thickness_mm + 1
        u, v = u[valid], v[valid]
        lengths = np.linalg.norm(nodes[v] - nodes[u], axis=1)
        heading = "N" if b == 0 else "E" if a == 0 else (0.707107, -b * 0.707107)
        edges.extend(zip(u.tolist(), v.tolist(), lengths.tolist(), [heading] * len(u)))
    elapsed = (perf_counter() - started) * 1000
    return GraphVariantResult(nodes, edges, xs, ys, required, axes_ms, nodes_ms,
                              elapsed - axes_ms - nodes_ms, {"seed_count": len(seeds)})
