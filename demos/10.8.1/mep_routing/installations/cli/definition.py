"""Declared Cli capabilities consumed by its interactive runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mep_routing.domain import Catalog
from mep_routing.graphs import GraphMode
from mep_routing.routing import SteinerTreeResult, solve_steiner_tree

from .catalog import CLI_MACHINE_CATALOG, CliMachine


CLI_GRAPH_MODES = tuple(GraphMode)
CLI_GRAPH_LABELS = (
    "Regular 200mm Grid",
    "Hannan Grid (numpy)",
    "Epsilon Grid (core-like numpy)",
    "Routing-Core Port: Simple Grid",
    "Medial Axis (sampled Voronoi)",
    "Cell Skeleton (orthogonal)",
    "Hanan + Voronoi (local links)",
    "Hanan + Cell Skeleton",
    "Straight Skeleton + inwall",
    "Union Straight Skeleton + inwall",
    "Hanan + Straight Skeleton (holes)",
    "Hanan + Straight Skeleton (boundary)",
    "Octilinear: terminals + access",
    "Octilinear: + concave corners",
    "Octilinear: + obstacle clearance",
)
CLI_STRATEGY_LABELS = ("Multi-terminal Steiner tree",)
CLI_SEARCH_BACKEND_LABELS = (
    "Routing-Core Port: Kou Steiner",
    "Kou nonnegative heuristics",
    "Line graph L(G) metric MST",
    "Directed root-path union (baseline)",
    "Directed Steiner arborescence (exact)",
    "Steiner: min bends",
    "Steiner: min bends + tees",
    "Steiner: min + fittings",
    "Steiner: min + fittings + grille entry",
    "Steiner: min + soft spacing",
)
CLI_SOFT_SPACING_BACKEND = 9
CLI_FITTING_BACKEND = 7
CLI_GRILLE_ENTRY_BACKEND = 8
CLI_FITTING_BACKENDS = (CLI_FITTING_BACKEND, CLI_GRILLE_ENTRY_BACKEND)
CLI_TEE_LENGTH_BACKENDS = (6, *CLI_FITTING_BACKENDS, CLI_SOFT_SPACING_BACKEND)
CLI_LENGTH_BACKENDS = (5, *CLI_TEE_LENGTH_BACKENDS)
CLI_DIRECTED_BACKENDS = (3, 4, *CLI_LENGTH_BACKENDS)
CLI_HEURISTIC_MODE_LABELS = ("Shortest-path distance",)
CLI_START_MODE_LABELS = ("Grille center", "Wall candidates")
CLI_PLACEMENT_GRIDS = {
    2: GraphMode.HANNAN_CELL,
    3: GraphMode.HANNAN_STRAIGHT_BOUNDARY,
}
CLI_AUTO_PLACEMENT_LABELS = (
    "Manual", "Routing-Core Workflow", "Virtual source (Hanan + Cell)",
    "Virtual source (Hanan + boundary skeleton)",
)


@dataclass(frozen=True)
class CliInstallationDefinition:
    """Cli catalog, graph, and supply-tree solver capabilities."""

    machine_catalog: Catalog[CliMachine]
    supply_graph_mode: GraphMode
    supply_tree_solver: Callable[..., SteinerTreeResult | None]
    graph_modes: tuple[GraphMode, ...] = CLI_GRAPH_MODES
    graph_labels: tuple[str, ...] = CLI_GRAPH_LABELS
    strategy_labels: tuple[str, ...] = CLI_STRATEGY_LABELS
    search_backend_labels: tuple[str, ...] = CLI_SEARCH_BACKEND_LABELS
    heuristic_mode_labels: tuple[str, ...] = CLI_HEURISTIC_MODE_LABELS
    start_mode_labels: tuple[str, ...] = CLI_START_MODE_LABELS
    auto_placement_labels: tuple[str, ...] = CLI_AUTO_PLACEMENT_LABELS
    virtual_placement_mode_index: int = 2
    yellow_placement_penalty_max_mm: int = 6000
    interactive_runtime_available: bool = True
    directed_backend_indices: tuple[int, ...] = CLI_DIRECTED_BACKENDS
    length_backend_indices: tuple[int, ...] = CLI_LENGTH_BACKENDS
    minimum_segment_length_factor_min: float = 0.25
    minimum_segment_length_factor_max: float = 3.0
    minimum_segment_length_factor_step: float = 0.05

    def placement_candidate_mode(self, placement_index):
        return CLI_PLACEMENT_GRIDS.get(placement_index)

    @property
    def default_machine(self) -> CliMachine:
        return self.machine_catalog.default


CLI_INSTALLATION = CliInstallationDefinition(
    machine_catalog=CLI_MACHINE_CATALOG,
    supply_graph_mode=GraphMode.CORE_SIMPLE,
    supply_tree_solver=solve_steiner_tree,
)
