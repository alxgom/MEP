"""Add finite diagonal connections to the already-built, merged Hanan network."""

from collections import defaultdict
from dataclasses import replace
from math import dist, sqrt

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

from mep_routing.geometry import iter_polygons
from mep_routing.geometry.directions import travel_direction
from .axes import merge_close_values


def _corners(region, *, reflex):
    for polygon in iter_polygons(region):
        polygon = orient(polygon)
        for ring in (polygon.exterior, *polygon.interiors):
            points = list(ring.coords)[:-1]
            for i, (x, y) in enumerate(points):
                ax, ay = points[i - 1]
                bx, by = points[(i + 1) % len(points)]
                cross = (x - ax) * (by - y) - (y - ay) * (bx - x)
                if (reflex and cross < -1e-6) or (not reflex and cross > 1e-6):
                    yield (round(x), round(y))


def _axes(mandatory, optional, slope, merge_mm):
    # y - slope * x is sqrt(2) times the signed perpendicular distance.
    protected = {y - slope * x for x, y in mandatory}
    values = {y - slope * x for x, y in optional} | protected
    if not merge_mm:
        return sorted(values)
    threshold = merge_mm * sqrt(2)
    optional_values = [k for k in values if all(abs(k - p) >= threshold for p in protected)]
    return sorted(protected | set(merge_close_values(optional_values, threshold)))


def build_octilinear_variant(base, free, region, walls, thickness, *, include_concave,
                             obstacles, clearance, merge_mm, filter_diagonals):
    baseline = base.runtime
    mandatory = {(round(x), round(y)) for x, y in base.variant.required_points}
    optional = set(_corners(region, reflex=True)) if include_concave else set()
    for obstacle in obstacles:
        for point in _corners(obstacle.buffer(clearance, join_style=2), reflex=False):
            # Rounded clearance vertices may lie up to sqrt(0.5) mm off the inset.
            if free.distance(Point(point)) <= sqrt(0.5):
                optional.add(point)
    seeds = mandatory | optional
    families = {s: _axes(mandatory, optional, s, merge_mm) for s in (-1, 1)}
    nodes = list(map(tuple, baseline.nodes.tolist()))
    node_at = {p: i for i, p in enumerate(nodes[:len(base.variant.nodes)])}
    edges = baseline.edge_list
    starts = np.asarray([nodes[u] for u, _, _, _ in edges]).reshape(-1, 2)
    ends = np.asarray([nodes[v] for _, v, _, _ in edges]).reshape(-1, 2)
    delta = ends - starts
    # Shaft adapters are inherited intact, including their original entry policy.
    ordinary = np.array([max(u, v) < len(base.variant.nodes) for u, v, _, _ in edges], dtype=bool)
    intersected_edges = defaultdict(set)
    diagonals = []
    minx, _, maxx, _ = region.bounds

    def index(point):
        if point not in node_at:
            node_at[point] = len(nodes)
            nodes.append(point)
        return node_at[point]

    for slope, offsets in families.items():
        denominator = delta[:, 1] - slope * delta[:, 0]
        for k in offsets:
            # Intersect the actual retained segments, never their infinite axes.
            t = np.divide(k + slope * starts[:, 0] - starts[:, 1], denominator,
                          out=np.full(len(edges), np.inf), where=denominator != 0)
            hits = np.flatnonzero(ordinary & (t >= 0) & (t <= 1))
            on_edge = defaultdict(list)
            for e in hits:
                x = starts[e, 0] if delta[e, 0] == 0 else (starts[e, 1] - k) / slope
                on_edge[(x, slope * x + k)].append(e)
            points = set(on_edge)
            points.update(p for p in seeds if p[1] - slope * p[0] == k)
            for other in families[-slope]:
                x = (other - k) / (2 * slope)
                points.add((x, slope * x + k))
            points = sorted(p for p in points if minx <= p[0] <= maxx)
            if len(points) < 2:
                continue
            coords = np.asarray(points)
            lines = shapely.linestrings(np.stack((coords[:-1], coords[1:]), axis=1))
            legal = shapely.covers(free, lines)
            # Classify the full passage through a wall before subdividing it:
            # extra intersections cannot turn a long wall overlap into a legal one.
            axis = LineString((points[0], points[-1]))
            for wall in walls:
                for part in shapely.get_parts(axis.intersection(wall)):
                    if part.length > thickness + 1:
                        legal &= ~shapely.relate_pattern(lines, part, "1********")
            for j in np.flatnonzero(legal):
                a, b = points[j:j + 2]
                u, v = index(a), index(b)
                diagonals.append((u, v, dist(a, b), travel_direction(a, b)))
                for point, node in ((a, u), (b, v)):
                    for e in on_edge.get(point, ()):
                        intersected_edges[node].add(e)

    array = np.asarray(nodes, dtype=np.float32).reshape(-1, 2)
    diagonals = filter_diagonals(array, diagonals)
    splits = defaultdict(set)
    for endpoint in {node for u, v, *_ in diagonals for node in (u, v)}:
        for edge_index in intersected_edges.get(endpoint, ()):
            splits[edge_index].add(endpoint)
    retained = []
    for i, edge in enumerate(edges):
        u, v, _, heading = edge
        interior = splits.get(i, set()) - {u, v}
        if not interior:
            retained.append(edge)
            continue
        chain = [u, *sorted(interior, key=lambda n: dist(nodes[u], nodes[n])), v]
        retained.extend((a, b, dist(nodes[a], nodes[b]), heading) for a, b in zip(chain, chain[1:]))
    info = {"seed_count": len(seeds), "mandatory_count": len(mandatory),
            "diagonal_axes": sum(map(len, families.values()))}
    return replace(base.variant, nodes=array, edges=retained + diagonals, diagnostics=info)
