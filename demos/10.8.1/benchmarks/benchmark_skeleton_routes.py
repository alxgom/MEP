"""Compare SAL routes on identical poses with and without skeleton generator holes."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

with redirect_stdout(io.StringIO()):
    import main as app
from mep_routing.geometry.polygons import iter_polygons
from mep_routing.graphs import GraphMode
from mep_routing.routing import count_segment_crossings, count_solution_turns, total_route_length


def run():
    rows = []
    for case in range(len(app.REAL_DWELLING_SCENARIOS)):
        app.dwelling_source_idx, app.real_scenario_idx = 0, case
        with redirect_stdout(io.StringIO()):
            app.graph_type_idx = int(GraphMode.HANNAN)
            app.dwelling_runtime.generate()
        pose = app.workbench_state.installation("sal").pose
        x, y, angle = pose.as_tuple()
        region = app.workbench_state.dwelling.workspace.lifecycle.routing_region
        holes = sum(len(p.interiors) for p in iter_polygons(region))
        for dx, rotation in ((0, 0), (100, 0), (0, 90)):
            pose.set((x + dx, y), angle + rotation)
            for mode in (GraphMode.HANNAN, GraphMode.HANNAN_STRAIGHT_BOUNDARY, GraphMode.HANNAN_UNION_STRAIGHT):
                app.graph_type_idx, app.router_backend_idx = int(mode), 0
                with redirect_stdout(io.StringIO()):
                    app.routing_controller.build_grid(machine_pins=app.routing_controller.machine_pins(*pose.as_tuple()))
                    routes, status, _, _ = app.routing_controller.solve_installations()
                rows.append(dict(case=case, holes=holes, pose=pose.as_tuple(), mode=mode.name, status=status,
                                 success=status.startswith("Success"), length_mm=round(total_route_length(routes or ()), 1),
                                 turns=count_solution_turns(routes or (), include_diagonal=True),
                                 crossing=count_segment_crossings(routes or ())))
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
