"""Write one comparable SAL measurement per real dwelling and seed policy to stdout."""
from contextlib import nullcontext, redirect_stdout
import csv
import io
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with redirect_stdout(io.StringIO()):
    import main as app
from mep_routing.graphs import GraphMode
from mep_routing.routing import count_segment_crossings, count_solution_turns, total_route_length


def measurements():
    modes = (GraphMode.HANNAN, GraphMode.OCTILINEAR_HANAN, GraphMode.OCTILINEAR_CONCAVE,
             GraphMode.OCTILINEAR_CLEARANCE)
    for case in range(len(app.REAL_DWELLING_SCENARIOS)):
        app.dwelling_source_idx, app.real_scenario_idx = 0, case
        app.graph_type_idx, app.router_backend_idx = int(GraphMode.HANNAN), 0
        with redirect_stdout(io.StringIO()):
            app.dwelling_runtime.generate()
        lifecycle = app.workbench_state.dwelling.workspace.lifecycle
        pose = app.workbench_state.installation("sal").pose.as_tuple()
        pins = app.routing_controller.machine_pins(*pose)
        for mode in modes:
            for policy in (("matched", "raw") if mode == modes[1] else
                           ("raw", "merged") if mode in modes[2:] else ("baseline",)):
                merge_mm = 120 if policy == "merged" else 0
                control = (patch("mep_routing.graphs.octilinear._axes", return_value=[])
                           if policy == "matched" else nullcontext())
                lifecycle.diagonal_merge_mm = merge_mm
                lifecycle.clear_hannan_templates()
                app.graph_type_idx = int(mode)
                with control, redirect_stdout(io.StringIO()):
                    graph = app.routing_controller.build_grid(machine_pins=pins)
                    start = perf_counter()
                    routes, status, solve_ms, _ = app.routing_controller.solve_installations()
                    run_ms = (perf_counter() - start) * 1000
                info = graph.variant.diagnostics
                solved = status.startswith("Success")
                yield dict(case=case, x=pose[0], y=pose[1], angle=pose[2], grid=mode.name,
                           policy=policy, merge_mm=merge_mm, seeds=0 if policy == "matched" else info.get("seed_count", 0),
                           axes=info.get("diagonal_axes", 0), nodes=len(graph.runtime.nodes),
                           edges=len(graph.runtime.edge_list), build_ms=round(graph.elapsed_ms, 2),
                           solver_ms=round(solve_ms, 2), run_ms=round(run_ms, 2),
                           solved=solved, length_mm=round(total_route_length(routes), 2) if solved else None,
                           turns=count_solution_turns(routes, include_diagonal=True) if solved else None,
                           crossings=count_segment_crossings(routes) if solved else None, status=status)


if __name__ == "__main__":
    writer = None
    for row in measurements():
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
