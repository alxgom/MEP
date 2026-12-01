"""Room straight skeletons and the demo's offset wall axes, in millimetres."""

from dataclasses import replace
from functools import lru_cache
from time import perf_counter

import numpy as np
import shapely

from mep_routing.geometry.polygons import iter_polygons
from .hybrid import cached_join_grids_locally, join_grids_locally
from .medial import MedialTemplate, attach_medial_points
from .variants import GraphVariantResult, build_hannan_variant, build_wall_grid


def _room_parts(region, rooms):
    remaining = region
    for room in rooms:
        zone = remaining.intersection(room)
        if zone.area:
            yield from iter_polygons(zone)
            remaining = remaining.difference(room)
    yield from iter_polygons(remaining)


@lru_cache(maxsize=16)
def cached_skeleton_arcs(region, rooms=()):
    from pysfcgal import Geometry

    vertices, pairs, indices = [], [], {}
    for polygon in _room_parts(region, rooms):
        # Normalize export noise at one micron before passing rings to CGAL.
        normalized = shapely.set_precision(polygon, 0.001).simplify(0)
        for part in iter_polygons(normalized):
            if part.is_empty:
                continue
            skeleton = Geometry.from_wkb(part.wkb).straight_skeleton()
            for arc in shapely.from_wkb(skeleton.to_wkb()).geoms:
                pair = []
                for xy in arc.coords:
                    point = tuple(xy[:2])
                    if point not in indices:
                        indices[point] = len(vertices)
                        vertices.append(point)
                    pair.append(indices[point])
                pairs.extend(zip(pair, pair[1:]))

    points = np.asarray(vertices, dtype=np.float64).reshape((-1, 2))
    points.setflags(write=False)
    return points, tuple(pairs)


@lru_cache(maxsize=16)
def cached_straight_grid(region, rooms, walls, wall_polys, thickness, offset, radius):
    xs, ys, wall_nodes, wall_edges = build_wall_grid(walls, offset, region, wall_polys, thickness)
    vertices, pairs = cached_skeleton_arcs(region, rooms)
    nodes, edges, _ = join_grids_locally(
        wall_nodes, wall_edges, np.asarray(vertices).reshape((-1, 2)), pairs, region,
        wall_polys, thickness, max_link_distance_mm=radius,
    )
    nodes.setflags(write=False)
    return MedialTemplate(nodes, tuple(edges), 0), xs, ys, len(pairs)


def build_straight_variant(*, allowed_region, rooms, walls, wall_polys, wall_thickness_mm,
                           wall_offset_mm, max_link_distance_mm, required_points, machine_polygon=None):
    started = perf_counter()
    template, xs, ys, arcs = cached_straight_grid(
        allowed_region, tuple(rooms), tuple(walls), tuple(wall_polys), wall_thickness_mm,
        wall_offset_mm, max_link_distance_mm,
    )
    static_ms = (perf_counter() - started) * 1000
    if machine_polygon is not None and template.edges:
        # Keep the fixed dwelling network. Drop spans that enter the machine.
        allowed_region = allowed_region.difference(machine_polygon)
        pairs = np.asarray([(u, v) for u, v, *_ in template.edges])
        segments = shapely.linestrings(template.nodes[pairs])
        keep = ~shapely.relate_pattern(segments, machine_polygon, "T********")
        used, renumbered = np.unique(pairs[keep], return_inverse=True)
        edges = [(int(u), int(v), edge[2], edge[3])
                 for (u, v), edge in zip(renumbered.reshape((-1, 2)),
                                         (e for e, ok in zip(template.edges, keep) if ok))]
        template = MedialTemplate(template.nodes[used], edges, 0)
    required = list(required_points)
    nodes, edges = attach_medial_points(template, required, allowed_region, wall_polys, wall_thickness_mm)
    elapsed = (perf_counter() - started) * 1000
    return GraphVariantResult(nodes, edges, xs, ys, required, static_ms, elapsed - static_ms, 0,
                              {"arcs": arcs})


def build_hannan_union_straight_variant(*, template, allowed_region, node_region, wall_polys,
                                       wall_thickness_mm, terminals, shaft_extraction, machine_access_points,
                                       machine_polygon, include_holes=True):
    started = perf_counter()
    # Skeleton geometry depends only on the dwelling. Even the boundary-only
    # experiment clips its candidates against the actual holes at routing time.
    source = allowed_region
    if not include_holes:
        source = shapely.union_all([shapely.Polygon(p.exterior) for p in iter_polygons(source)])
    vertices, arcs = cached_skeleton_arcs(source)
    usable = node_region if machine_polygon is None else node_region.difference(machine_polygon)
    segments = shapely.linestrings(vertices[np.asarray(arcs, dtype=int).reshape((-1, 2))])
    parts = shapely.get_parts(shapely.intersection(segments, usable))
    lines = parts[(shapely.get_type_id(parts) == 1) & (shapely.length(parts) > 1e-4)]
    ends = np.stack((shapely.get_point(lines, 0), shapely.get_point(lines, -1)), axis=1)
    skeleton_nodes, indices = np.unique(shapely.get_coordinates(ends), axis=0, return_inverse=True)
    skeleton_edges = tuple(map(tuple, indices.reshape((-1, 2))))
    skeleton_ms = (perf_counter() - started) * 1000
    hanan = build_hannan_variant(
        template=template, allowed_region=allowed_region, node_region=node_region, wall_polys=wall_polys,
        wall_thickness_mm=wall_thickness_mm, terminals=terminals, shaft_extraction=shaft_extraction,
        machine_access_points=machine_access_points,
    )
    join_started = perf_counter()
    free = allowed_region if machine_polygon is None else allowed_region.difference(machine_polygon)
    base_edges = hanan.edges
    if machine_polygon is not None and base_edges:
        pairs = np.asarray([(u, v) for u, v, *_ in base_edges])
        blocked = shapely.relate_pattern(shapely.linestrings(hanan.nodes[pairs]), machine_polygon, "T********")
        base_edges = [edge for edge, hit in zip(base_edges, blocked) if not hit]
    nodes, edges, info = cached_join_grids_locally(
        hanan.nodes, base_edges, skeleton_nodes, skeleton_edges, free,
        wall_polys, wall_thickness_mm, max_link_distance_mm=None,
    )
    return replace(hanan, nodes=nodes, edges=edges, axes_ms=hanan.axes_ms + skeleton_ms,
                   edges_ms=hanan.edges_ms + (perf_counter() - join_started) * 1000,
                   diagnostics={**info, "arcs": len(arcs), "hanan_edges": len(hanan.edges)})
