"""GLL discretization and field domains derived from one parent mesh."""

from dataclasses import dataclass

import firedrake as fd
import numpy as np
from FIAT.quadrature import GaussLobattoLegendreQuadratureLineRule
from FIAT.reference_element import TensorProductCell, UFCInterval
from finat.point_set import PointSet
from finat.quadrature import QuadratureRule, TensorProductQuadratureRule


def gll_quadrature(degree, dimension):
    line = UFCInterval()
    rule = GaussLobattoLegendreQuadratureLineRule(line, degree + 1)
    # Sibling submeshes may reverse facet axes. Supply both the reference cell
    # and point permutations; bare quadrature values suffice only within one mesh.
    indices = np.arange(degree + 1)
    orientations = (np.array([indices, indices[::-1]]),)
    # Each factor needs independent point indices, even with identical values.
    return TensorProductQuadratureRule([
        QuadratureRule(PointSet(rule.get_points()), rule.get_weights(),
                       ref_el=line, io_ornt_map_tuple=orientations)
        for _ in range(dimension)
    ], ref_el=TensorProductCell(*([line] * dimension)))


def box_mesh(cells, size):
    mesh = fd.BoxMesh(*cells, *size, hexahedral=True)
    if mesh.comm.size != 1:
        raise ValueError("the educational Firedrake backend requires one MPI rank")
    return mesh


@dataclass(frozen=True)
class CoupledMeshes:
    parent: object
    fluid: object
    solid: object
    interface_id: int


def fluid_solid_meshes(parent, fluid_ids=(10,), solid_ids=(20,), interface_id=30):
    """Extract compact field domains, inheriting interface labels from the parent.

    The caller marks parent cells with material IDs before constructing spaces.
    Hex DGT facet markers are unsupported in Firedrake 2026.4.1, so label facets
    through PETSc topology once, using adjacent cell regions (no coordinate match).
    """
    fluid_ids, solid_ids = set(fluid_ids), set(solid_ids)
    if not fluid_ids or not solid_ids or fluid_ids & solid_ids:
        raise ValueError("fluid and solid material regions must be disjoint and nonempty")
    dm = parent.topology_dm
    regions = {dm.getLabelValue("Cell Sets", c) for c in range(*dm.getHeightStratum(0))}
    if not regions <= fluid_ids | solid_ids or not regions & fluid_ids or not regions & solid_ids:
        raise ValueError("each parent cell must belong to exactly one coupled domain")
    count = 0
    for facet in range(*dm.getHeightStratum(1)):
        support = dm.getSupport(facet)
        if len(support) == 2:
            a, b = (dm.getLabelValue("Cell Sets", int(c)) for c in support)
            if (a in fluid_ids and b in solid_ids) or (b in fluid_ids and a in solid_ids):
                dm.setLabelValue("Face Sets", facet, interface_id)
                count += 1
    if not count:
        raise ValueError("no fluid-solid facets in the parent mesh")
    return CoupledMeshes(
        parent, fd.Submesh(parent, subdomain_id=sorted(fluid_ids)),
        fd.Submesh(parent, subdomain_id=sorted(solid_ids)), interface_id,
    )
