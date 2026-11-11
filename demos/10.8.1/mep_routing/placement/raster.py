"""Raster geometry for machine placement overlays."""

from dataclasses import dataclass
import math

import numpy as np
import shapely
from shapely.geometry import MultiPoint

from .feasibility import machine_footprints_fit


PLACEMENT_MASK_STEP_MM = 50


@dataclass(frozen=True, eq=False)
class PlacementRaster:
    origin_mm: tuple[int, int]
    step_mm: int
    visible: np.ndarray
    valid: np.ndarray


def placement_grid(region, step):
    x0, y0, x1, y1 = region.bounds
    origin = math.floor(x0 / step) * step, math.floor(y0 / step) * step
    x = np.arange(origin[0], x1, step)[None, :]
    y = np.arange(origin[1], y1, step)[:, None]
    return origin, x, y


def _swept_footprints(polygon, centers, step):
    # Pin coordinates are rounded to whole millimetres at each pose. Allow for
    # their offsets to differ by up to 1 mm from the geometry at the origin.
    margin = step / 2 + 1
    square = np.array([(-margin, -margin), (-margin, margin), (margin, margin), (margin, -margin)])
    corners = np.asarray(polygon.exterior.coords)[:-1]
    envelope = MultiPoint((corners[:, None, :] + square).reshape(-1, 2)).convex_hull
    return shapely.polygons(centers[:, None, :] + np.asarray(envelope.exterior.coords))


def machine_fit_raster(region, body, obstacles, clearance_blocks, rooms, extension_options=()):
    """Require the body and at least one option per port to fit each center tile."""
    if region is None or region.is_empty:
        return None
    step = PLACEMENT_MASK_STEP_MM
    origin, x, y = placement_grid(region, step)
    x, y = np.broadcast_arrays(x + step / 2, y + step / 2)
    visible = shapely.contains_xy(region, x, y)
    centers = np.column_stack((x[visible], y[visible]))
    footprints = _swept_footprints(body, centers, step)
    shapely.prepare(region)
    # A single prepared obstacle geometry gives the same contact check as
    # checking walls, columns and shafts one at a time.
    obstacles = shapely.union_all(obstacles)
    shapely.prepare(obstacles)
    for room in rooms:
        shapely.prepare(room)
    valid = np.zeros_like(visible)
    valid[visible] = machine_footprints_fit(footprints, region, (obstacles,), clearance_blocks, rooms)
    for options in extension_options:
        if not np.any(valid):
            break
        centers = np.column_stack((x[valid], y[valid]))
        port_fits = np.zeros(len(centers), dtype=bool)
        for extension in options:
            footprints = _swept_footprints(extension, centers, step)
            port_fits |= machine_footprints_fit(footprints, region, (obstacles,), (), ())
        valid[valid] = port_fits
    visible.setflags(write=False)
    valid.setflags(write=False)
    return PlacementRaster(origin, step, visible, valid)
