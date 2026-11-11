from types import SimpleNamespace

from shapely.geometry import Polygon, box

from mep_routing.domain import machine_pins
from mep_routing.installations.sal.catalog import SAL_OZEO_FLAT_MACHINE
from mep_routing.placement import PlacementSession


def _session(graph_builder=lambda **kwargs: None):
    return PlacementSession(
        machine_area=1.0,
        machine_pins=lambda x, y, angle: {
            "body_corners": ((x - 1, y - 1), (x + 1, y - 1), (x + 1, y + 1), (x - 1, y + 1)),
        },
        representative_point=lambda shape: (shape.centroid.x, shape.centroid.y),
        route_room_polygon=lambda name: None,
        local_axis_to_world=lambda angle, axis: axis,
        graph_builder=graph_builder,
        shaft_nodes=lambda env, index: ((), None),
    )


def test_bind_resets_cached_fields_and_tracks_clearance_regions():
    session = _session()
    session.scores, session.fields = {1: 2}, {"shaft": {}}
    region = Polygon(((0, 0), (10, 0), (10, 10), (0, 10)))
    blocked = Polygon(((0, 0), (2, 0), (2, 2), (0, 2)))

    session.bind(SimpleNamespace(), (), {}, (), region, None, (blocked,))

    assert session.scores == {}
    assert session.fields == {}
    assert session.clearance_blocks == (blocked,)
    assert session.placeable_region.area == 96.0


def test_torque_rotation_does_not_rebuild_graph():
    rebuilds = []
    session = _session(lambda **kwargs: rebuilds.append(kwargs))
    session.rotation_scores.update({"selected": "V"})

    angle = session.apply_rotation_mode(0, (5, 5), 90)

    assert angle == 90
    assert session.rotation_scores["selected"] == "Torque"
    assert rebuilds == []


def test_physical_fit_mask_respects_room_boundaries_obstacles_and_rotation():
    session = _session()
    session.machine_pins = lambda x, y, angle: machine_pins(SAL_OZEO_FLAT_MACHINE, x, y, angle)
    region = box(0, 0, 2000, 2000)
    rooms = tuple(SimpleNamespace(polygon=room) for room in (
        box(0, 0, 1000, 2000), box(1000, 0, 2000, 2000),
    ))
    session.bind(SimpleNamespace(), rooms, {}, (), region, None, (box(400, 1300, 600, 1800),),
                 walls=(box(450, 0, 500, 450),), columns=(box(1350, 200, 1400, 250),),
                 shafts=(box(1450, 1350, 1500, 1400),))
    mask = session.physical_fit_mask(0)
    rotated = session.physical_fit_mask(90)

    def fits(raster, x, y):
        return raster.valid[y // raster.step_mm, x // raster.step_mm]

    assert fits(mask, 575, 925)
    for x, y in ((975, 925), (475, 325), (1425, 325), (1475, 1375), (525, 1525)):
        assert not fits(mask, x, y)
    assert not fits(mask, 275, 925)
    assert fits(rotated, 275, 925)
    assert session.physical_fit_mask(360) is mask
    session.bind(SimpleNamespace(), rooms, {}, (), region, None, ())
    assert session.physical_fit_mask(0) is not mask

