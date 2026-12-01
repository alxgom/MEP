import shapely
from shapely.geometry import LineString, box

from mep_routing.graphs.straight import build_straight_variant, cached_straight_grid


def build(region, *, rooms=(), walls=(), machine=None, endpoints=()):
    return build_straight_variant(allowed_region=region, rooms=rooms, walls=walls, wall_polys=(),
                                 wall_thickness_mm=150, wall_offset_mm=100, max_link_distance_mm=600,
                                 machine_polygon=machine, required_points=endpoints)


def lines(grid):
    return [LineString((grid.nodes[u], grid.nodes[v])) for u, v, *_ in grid.edges]


def test_rectangle_has_four_diagonals_and_a_central_trunk():
    region = box(0, 0, 4000, 2000)
    grid = build(region)
    assert len(grid.edges) == grid.diagnostics["arcs"] == 5
    assert any(line.equals(LineString(((1000, 1000), (3000, 1000)))) for line in lines(grid))


def test_room_partition_and_wall_axes_survive_machine_moves_and_respect_holes():
    rooms = (box(0, 0, 4000, 2000), box(0, 2000, 4000, 4000))
    region = shapely.union_all(rooms).difference(box(2900, 2700, 3100, 3000))
    wall = LineString(((0, 2000), (4000, 2000)))
    base = build(region, rooms=rooms, walls=(wall,))
    assert 1900 in base.axes_y and 2100 in base.axes_y
    assert any(line.distance(shapely.Point(2000, 1000)) < 0.001 for line in lines(base))
    machine = box(1600, 700, 2000, 1100)
    hits = cached_straight_grid.cache_info().hits
    live = build(region, rooms=rooms, walls=(wall,), machine=machine, endpoints=((2250, 1150),))
    assert cached_straight_grid.cache_info().hits == hits + 1
    assert all(region.difference(machine).covers(line) for line in lines(live))
    assert any((2250, 1150) in line.coords for line in lines(live))
