"""Compare complete grid builds before and after a 100 mm machine move."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from statistics import median
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main as app
from mep_routing.graphs import GraphMode
from mep_routing.graphs.cells import cached_cell_template, cached_machine_cell_template
from mep_routing.graphs.hybrid import _cached_join
from mep_routing.graphs.medial import cached_medial_template
from mep_routing.graphs.straight import cached_straight_grid, cached_skeleton_arcs


def run(cases=3, repeats=3):
    modes = (GraphMode.REGULAR, GraphMode.HANNAN, GraphMode.MEDIAL_AXIS, GraphMode.CELL_SKELETON,
             GraphMode.HANNAN_CELL, GraphMode.STRAIGHT_SKELETON, GraphMode.UNION_STRAIGHT_SKELETON,
             GraphMode.HANNAN_UNION_STRAIGHT, GraphMode.HANNAN_STRAIGHT_BOUNDARY)
    rows = {mode: [] for mode in modes}
    for case in range(min(cases, len(app.REAL_DWELLING_SCENARIOS))):
        app.dwelling_source_idx, app.real_scenario_idx = 0, case
        with redirect_stdout(io.StringIO()):
            app.dwelling_runtime.generate()
        lifecycle = app.workbench_state.dwelling.workspace.lifecycle
        x, y, angle = app.workbench_state.installation("sal").pose.as_tuple()
        pins = [app.routing_controller.machine_pins(x + dx, y, angle) for dx in (0, 100)]
        for repeat in range(repeats):
            for mode in modes if repeat % 2 == 0 else reversed(modes):
                lifecycle.clear_hannan_templates()
                for cache in (cached_cell_template, cached_machine_cell_template, cached_medial_template,
                              _cached_join, cached_straight_grid, cached_skeleton_arcs):
                    cache.cache_clear()
                first, moved = [lifecycle.build_selected(mode, p, angle) for p in pins]
                rows[mode].append((first.elapsed_ms, moved.elapsed_ms))
    for mode, times in rows.items():
        first, moved = zip(*times)
        print(f"{mode.name:18} n={len(times)}  cold {median(first):6.1f} ms  moved {median(moved):6.1f} ms")


if __name__ == "__main__":
    run()
