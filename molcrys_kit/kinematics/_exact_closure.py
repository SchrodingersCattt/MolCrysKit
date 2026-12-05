"""Reference invariants for mapped bounded-exact endpoint pairs."""

import numpy as np

from .constraints import DistanceConstraint
from .errors import EndpointRepresentationError
from .observables import GeometrySnapshot
from .ring import _marked_stereocenters
from .ring_system import _atom_stereo_invariants


def closure_invariants(view, target, policy):
    centers = set(_marked_stereocenters(view))
    start = GeometrySnapshot(view.atom_ids, view.positions, view.lattice, view.pbc)
    finish = GeometrySnapshot(view.atom_ids, target, view.lattice, view.pbc)
    invariants = _atom_stereo_invariants(view, centers, start)
    for stereo in invariants:
        v0 = float(stereo.observable.value(start)[0])
        v1 = float(stereo.observable.value(finish)[0])
        if v0 * v1 <= 0:
            raise EndpointRepresentationError(message=f"{stereo.name}: endpoint changes or loses handedness")
    stretch = policy.max_bond_length_change_A
    if stretch is None:
        stretch = 2 * policy.max_local_displacement_A
    for component in view.components:
        graph = view.component_graph(component.index)
        for i, j in sorted(graph.edges()):
            first, second = component.atom_ids[i], component.atom_ids[j]
            a, b = view.index(first), view.index(second)
            length = float(np.linalg.norm(view.positions[a] - view.positions[b]))
            final_length = float(np.linalg.norm(target[a] - target[b]))
            if abs(final_length - length) > stretch:
                raise EndpointRepresentationError(message=(
                    f"bond {first!r}–{second!r} changes by {abs(final_length-length):.6g} A; limit is {stretch:.6g} A"
                ))
            invariants.append(DistanceConstraint(first, second, tolerance=0., bounds=(max(0., length-stretch), length+stretch),
                                                 name=f"bounded_exact_bond:{first}:{second}"))
    return tuple(invariants)
