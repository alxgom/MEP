"""Concrete capability definition for the current Sal installation.

This is intentionally a compact description of Demo 10.8.1 behavior.  It is
not a generic installation framework; consumers can use the definition as the
single seam for selecting Sal machines, graphs, and solver strategies.
"""

from dataclasses import dataclass

from shapely.geometry import LineString

from mep_routing.domain import Catalog, MachineSpec, port_access_specs
from mep_routing.routing.search import SearchBackend

from .catalog import SAL_MACHINE_CATALOG, SAL_OZEO_FLAT_MACHINE
from .orchestration import SalRoutingStrategy
from .routes import LARGE_DUCT_ROUTE_NAMES
from .route_plan import SalRoutePlan, build_sal_route_plan


SAL_GRAPH_MODES = (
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

SAL_STRATEGY_LABELS = (
    "Greedy (Dual-Sort)",
    "First Fit",
    "Best Fit",
    "Negotiated Congestion",
    "Negotiated Congestion (Favour Large)",
    "Min-Cost Flow (Small Pins)",
    "Min-Cost Flow (Two-Stage)",
)

SAL_SEARCH_BACKEND_LABELS = (
    "State-expanded A*",
    "Line graph L(G) A*",
    "Line graph L(G) GBFS",
    "State A* (hard min pieces)",
    "Line graph A* (hard min pieces)",
    "State A* (soft spacing)",
)

SAL_HEURISTIC_MODE_LABELS = (
    "Pin + bends",
    "Pin distance",
    "Machine envelope",
    "Zero",
)


@dataclass(frozen=True)
class SalInstallationDefinition:
    """Machines and routing capabilities supported by Sal in this demo."""

    machines: tuple[MachineSpec, ...]
    graph_modes: tuple[str, ...]
    routing_strategies: tuple[SalRoutingStrategy, ...]
    strategy_labels: tuple[str, ...]
    search_backends: tuple[SearchBackend, ...]
    search_backend_labels: tuple[str, ...]
    heuristic_mode_labels: tuple[str, ...]
    large_route_names: frozenset[str]
    default_machine: MachineSpec
    default_graph_mode: str
    default_routing_strategy: SalRoutingStrategy
    default_search_backend: SearchBackend
    default_heuristic_mode: str
    machine_catalog: Catalog[MachineSpec] = SAL_MACHINE_CATALOG

    def placement_stub_options(self, pins, angle):
        """Return the alternative duct stub footprints for each SAL port."""
        machine = self.default_machine
        by_pin = {}
        for access in port_access_specs(machine, pins, angle):
            pin = access["pin"]
            diameter = (
                machine.large_duct_diameter_mm if pin in ("left_mid", "right_mid")
                else machine.small_duct_diameter_mm
            )
            footprint = LineString((access["pin_point"], access["access_point"])).buffer(
                diameter / 2, cap_style="flat",
            )
            by_pin.setdefault(pin, []).append(footprint)
        return tuple(tuple(options) for options in by_pin.values())

    def is_large_route(self, route_name: str) -> bool:
        return route_name in self.large_route_names

    def route_diameter_mm(self, route_name: str) -> int:
        return self.default_machine.route_diameter_mm(route_name)

    def build_route_plan(self, terminals, machine_center) -> SalRoutePlan:
        return build_sal_route_plan(terminals, machine_center)


SAL_INSTALLATION = SalInstallationDefinition(
    machines=(SAL_OZEO_FLAT_MACHINE,),
    graph_modes=SAL_GRAPH_MODES,
    routing_strategies=tuple(SalRoutingStrategy),
    strategy_labels=SAL_STRATEGY_LABELS,
    search_backends=tuple(SearchBackend),
    search_backend_labels=SAL_SEARCH_BACKEND_LABELS,
    heuristic_mode_labels=SAL_HEURISTIC_MODE_LABELS,
    large_route_names=LARGE_DUCT_ROUTE_NAMES,
    default_machine=SAL_OZEO_FLAT_MACHINE,
    default_graph_mode=SAL_GRAPH_MODES[1],
    default_routing_strategy=SalRoutingStrategy.FIRST_FIT,
    default_search_backend=SearchBackend.STATE_ASTAR,
    default_heuristic_mode=SAL_HEURISTIC_MODE_LABELS[0],
)
