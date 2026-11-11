from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Point

from .scoring import machine_polygon_from_pins


def is_machine_placement_valid(
    cx,
    cy,
    pins,
    routing_region,
    walls,
    columns,
    shafts,
    blocked_vertical_regions=(),
    room_regions=(),
):
    machine_poly = machine_polygon_from_pins(pins)

    if (
        routing_region is None
        or routing_region.is_empty
        or not routing_region.covers(Point(cx, cy))
    ):
        return False
    return bool(machine_footprints_fit(
        machine_poly, routing_region, (*walls, *columns, *shafts), blocked_vertical_regions, room_regions,
    ))


def machine_footprints_fit(footprints, region, obstacles, clearance_blocks, rooms):
    """Evaluate the same footprint constraints for one pose or a raster batch."""
    fit = shapely.covers(region, footprints)
    if not np.any(fit):
        return fit
    if rooms:
        in_room = np.zeros_like(fit)
        for room in rooms:
            in_room |= shapely.covers(room, footprints)
        fit = fit & in_room
    for obstacle in obstacles:
        if not np.any(fit):
            return fit
        fit = fit & ~shapely.intersects(obstacle, footprints)
    for block in clearance_blocks:
        if np.any(fit & shapely.intersects(block, footprints)):
            fit = fit & (shapely.area(shapely.intersection(block, footprints)) <= 1e-7)
    return fit


def candidate_machine_rooms(rooms, min_area, placeable_region=None):
    def available_area(room):
        polygon = getattr(room, "polygon", None)
        if polygon is None or polygon.is_empty:
            return 0.0
        return polygon.area if placeable_region is None else polygon.intersection(placeable_region).area

    candidates = [
        room
        for room in rooms
        if getattr(room, "has_cover", False)
        and hasattr(room, "polygon")
        and not room.polygon.is_empty
        and available_area(room) >= min_area
    ]
    return candidates or [
        room
        for room in rooms
        if hasattr(room, "polygon")
        and not room.polygon.is_empty
        and available_area(room) > 1e-7
    ]
