import numpy as np
from shapely.geometry import box

from mep_routing.graphs.lifecycle import GraphLifecycle


def port_specs(pins, _angle):
    return [
        {"pin": name, "out_dir": "E", "access_point": point}
        for name, point in pins.items()
    ]


def make_lifecycle(*, terminals=None):
    return GraphLifecycle(
        routing_region=box(0, 0, 1000, 1000),
        wall_polygons=(),
        covers=(),
        columns=(),
        shafts=(),
        walls=(),
        terminals=terminals or {"bath": (500, 500)},
        shaft_extraction=None,
        shaft_core_entry_specs=(),
        grid_spacing_mm=100,
        scaffold_spacing_mm=400,
        wall_thickness_mm=20,
        wall_clearance_mm=0,
        epsilon_mm=100,
        port_access_specs=port_specs,
    )


def test_commit_runtime_restricts_machine_pin_edges_by_access_direction():
    lifecycle = make_lifecycle()
    runtime = lifecycle.commit_runtime(
        np.asarray(((0, 0), (100, 0), (0, 100)), dtype=np.float32),
        [(0, 1, 100.0, "E"), (0, 2, 100.0, "N")],
        {"supply": (0, 0)},
        0,
    )

    assert runtime.edge_list == [(0, 1, 100.0, "E")]
    assert runtime.adjacency[0] == [(1, 100.0, "E")]


def test_lifecycle_builds_base_regular_and_caches_hannan_static_axes():
    lifecycle = make_lifecycle()

    base = lifecycle.build_base_regular()
    first = lifecycle.hannan_template(shift_walls=True)
    second = lifecycle.hannan_template(shift_walls=True)

    assert base is not None
    assert len(base.nodes) > 0
    assert first is second
    lifecycle.clear_hannan_templates()
    assert lifecycle.hannan_template(shift_walls=True) is not first


def test_lifecycle_epsilon_mode_preserves_machine_access_points():
    lifecycle = make_lifecycle()

    result = lifecycle.build_selected(2, {"supply": (300, 500)}, 0)

    assert result is not None
    assert result.variant is not None
    assert (300.0, 500.0) in {tuple(node) for node in result.runtime.nodes}


def test_dynamic_obstacle_preserves_terminal_node_when_it_matches_graph_node():
    lifecycle = make_lifecycle(terminals={"bath": (10, 0)})
    runtime = lifecycle.commit_runtime(
        np.asarray(((0, 0), (10, 0), (20, 0)), dtype=np.float32),
        [(0, 1, 10.0, "E"), (1, 2, 10.0, "E")],
        {},
        0,
    )

    result = lifecycle.apply_dynamic_obstacle(runtime, box(8, -2, 12, 2), {}, 0, clearance_mm=0)

    assert result.blocked_node_count == 0
    assert result.blocked_edge_count == 0
    assert result.env.adj[1] == [(0, 10.0, "W"), (2, 10.0, "E")]


def test_union_skeleton_crosses_shared_room_seam_as_one_trunk():
    from mep_routing.graphs import GraphMode

    lifecycle = make_lifecycle()
    lifecycle.routing_region = box(0, 0, 4000, 2000)
    lifecycle.room_polygons = (box(0, 0, 2000, 2000), box(2000, 0, 4000, 2000))
    lifecycle.terminals = {}
    room = lifecycle.build_selected(GraphMode.STRAIGHT_SKELETON, {}, 0).variant
    union = lifecycle.build_selected(GraphMode.UNION_STRAIGHT_SKELETON, {}, 0).variant
    assert room.diagnostics["arcs"] == 8
    assert union.diagnostics["arcs"] == 5
    assert any({tuple(union.nodes[u]), tuple(union.nodes[v])} == {(1000, 1000), (3000, 1000)}
               for u, v, *_ in union.edges)


def test_hanan_union_straight_preserves_axes_and_nodes_diagonal_crossings():
    from mep_routing.graphs import GraphMode

    lifecycle = make_lifecycle()
    lifecycle.routing_region = box(0, 0, 4000, 2000)
    lifecycle.room_polygons = (box(0, 0, 2000, 2000), box(2000, 0, 4000, 2000))
    hanan = lifecycle.build_selected(GraphMode.HANNAN, {}, 0).variant
    hybrid = lifecycle.build_selected(GraphMode.HANNAN_UNION_STRAIGHT, {}, 0).variant
    assert (hybrid.axes_x, hybrid.axes_y) == (hanan.axes_x, hanan.axes_y)
    assert hybrid.diagnostics["arcs"] == 5
    headings = {}
    for u, v, *_ in hybrid.edges:
        dx, dy = hybrid.nodes[v] - hybrid.nodes[u]
        kind = "diagonal" if dx and dy else "orthogonal"
        for index in (u, v):
            headings.setdefault(index, set()).add(kind)
    assert any(len(kinds) == 2 for kinds in headings.values())


def test_skeleton_crossings_use_no_extra_axes_or_cardinal_links_in_rotated_corridor():
    import math
    from shapely import Polygon
    from mep_routing.graphs import GraphMode
    from mep_routing.installations.cli.solver_backends import solve_cli_tree

    lifecycle = make_lifecycle()
    lifecycle.routing_region = Polygon([(0, 0), (6400, 4800), (5200, 6400), (-1200, 1600)])
    lifecycle.terminals = {"start": (200, 1400), "end": (5000, 5000)}
    lengths = []
    for mode in (GraphMode.HANNAN, GraphMode.HANNAN_UNION_STRAIGHT):
        result = lifecycle.build_selected(mode, {}, 0)
        runtime = result.runtime
        targets = [int(runtime.spatial_index.query(p)[1]) for p in lifecycle.terminals.values()]
        tree = solve_cli_tree(2, runtime.nodes, runtime.adjacency, targets, bend_penalty=4000, angular=True)
        lengths.append(sum(math.dist(runtime.nodes[u], runtime.nodes[v]) for u, v in tree.tree_edges))
        if mode.angle_costs:
            assert result.variant.diagnostics["links"] == 0
            assert np.isclose(tree.score.total, lengths[-1])  # zero fitting cost
    np.testing.assert_allclose(lengths, (8400, 6000))


def test_hole_policy_changes_skeleton_but_both_grids_exclude_obstacle():
    from shapely import LineString
    from mep_routing.graphs import GraphMode

    lifecycle = make_lifecycle()
    hole = box(2200, 800, 2800, 1200)
    lifecycle.routing_region = box(0, 0, 5000, 2000).difference(hole)
    shapes = []
    for mode in (GraphMode.HANNAN_STRAIGHT_BOUNDARY, GraphMode.HANNAN_UNION_STRAIGHT):
        grid = lifecycle.build_selected(mode, {}, 0).variant
        assert all(not LineString((grid.nodes[u], grid.nodes[v])).relate_pattern(hole, "T********")
                   for u, v, *_ in grid.edges)
        shapes.append(grid.diagnostics["arcs"])
    assert shapes[0] == 5 < shapes[1]


def test_octilinear_hanan_nodes_all_crossings_and_keeps_manhattan_alternatives():
    from mep_routing.graphs import GraphMode
    from mep_routing.installations.cli.solver_backends import solve_cli_tree

    points = {"start": (200, 200), "end": (700, 700), "odd": (401, 400)}
    lifecycle = make_lifecycle(terminals=points)
    graph = lifecycle.build_selected(GraphMode.OCTILINEAR_HANAN, {}, 0).runtime
    node_at = {tuple(xy): i for i, xy in enumerate(graph.nodes)}
    assert len(node_at) == len(graph.nodes)
    # x-y=0 intersects x+y=801 between integer millimetres.
    assert (400.5, 400.5) in node_at
    directions = {edge[2] for edge in graph.adjacency[node_at[points["odd"]]]}
    assert len(directions) == 8
    for u, v, length, _ in graph.edge_list:
        dx, dy = abs(graph.nodes[u] - graph.nodes[v])
        assert dx == 0 or dy == 0 or dx == dy
        assert np.isclose(length, np.hypot(dx, dy))
    ends = [node_at[points[k]] for k in ("start", "end")]
    both = solve_cli_tree(2, graph.nodes, graph.adjacency, ends, bend_penalty=0, angular=True)
    cardinal = {u: [e for e in edges if isinstance(e[2], str)] for u, edges in graph.adjacency.items()}
    ortho = solve_cli_tree(2, graph.nodes, cardinal, ends, bend_penalty=0)
    assert np.isclose(both.score.total, np.hypot(500, 500))
    assert np.isclose(ortho.score.total, 1000)


def test_octilinear_edges_cannot_bridge_a_hole():
    import shapely
    from mep_routing.graphs import GraphMode

    lifecycle = make_lifecycle(terminals={"start": (200, 200), "end": (800, 800)})
    lifecycle.routing_region = lifecycle.routing_region.difference(box(450, 450, 550, 550))
    graph = lifecycle.build_selected(GraphMode.OCTILINEAR_HANAN, {}, 0).variant
    lines = shapely.linestrings(graph.nodes[[(u, v) for u, v, *_ in graph.edges]])
    assert len(lines) and shapely.covers(lifecycle.routing_region, lines).all()


def test_progressive_diagonals_only_split_existing_hanan_edges():
    import shapely
    from shapely.geometry import LineString
    from mep_routing.graphs import GraphMode

    lifecycle = make_lifecycle(terminals={"a": (230, 240), "b": (790, 710)})
    hole = box(480, 340, 570, 450)
    lifecycle.routing_region = box(0, 0, 1000, 1000).difference(hole).difference(box(0, 700, 300, 1000))
    lifecycle.columns = (hole,)
    lifecycle.wall_clearance_mm = 35
    pins = {"supply": (350, 240)}
    base = lifecycle.build_selected(GraphMode.HANNAN, pins, 0)

    def geometry(graph):
        edges = [(u, v) for u, v, _, heading in graph.edge_list if isinstance(heading, str)]
        return shapely.union_all(shapely.linestrings(graph.nodes[edges]))

    original = geometry(base.runtime)
    for mode in (GraphMode.OCTILINEAR_HANAN, GraphMode.OCTILINEAR_CONCAVE, GraphMode.OCTILINEAR_CLEARANCE):
        result = lifecycle.build_selected(mode, pins, 0)
        assert result.variant.axes_x == base.variant.axes_x
        assert result.variant.axes_y == base.variant.axes_y
        assert original.equals(geometry(result.runtime))
        np.testing.assert_array_equal(result.runtime.nodes[:len(base.runtime.nodes)], base.runtime.nodes)
        for u, v, *_ in base.runtime.edge_list:
            line = LineString(base.runtime.nodes[[u, v]])
            pending, seen = [u], {u}
            while pending and v not in seen:
                for nxt, _, heading in result.runtime.adjacency[pending.pop()]:
                    if nxt not in seen and isinstance(heading, str) and line.covers(shapely.Point(result.runtime.nodes[nxt])):
                        pending.append(nxt)
                        seen.add(nxt)
            assert v in seen


def test_diagonal_merging_keeps_each_mandatory_axis_at_its_original_offset():
    from mep_routing.graphs.octilinear import _axes

    protected = {(500, 500), (515, 520)}
    optional = {(505, 510), (510, 520), (500, 790), (510, 810)}
    for slope in (-1, 1):
        keep = {y - slope*x for x, y in protected}
        merged = set(_axes(protected, optional, slope, 120))
        assert keep <= merged <= set(_axes(protected, optional, slope, 0))
        assert all(abs(k-p) >= 120*np.sqrt(2) for k in merged - keep for p in keep)
