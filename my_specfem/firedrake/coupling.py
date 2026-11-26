"""One interface weak form produces the two transpose-related surface loads."""

import firedrake as fd

from .discretization import gll_quadrature


class FluidSolidInterface:
    def __init__(self, meshes, acoustic, elastic):
        if acoustic.space.mesh() is not meshes.fluid or elastic.space.mesh() is not meshes.solid:
            raise ValueError("operators must use the two submeshes from the same parent")
        if acoustic.degree != elastic.degree:
            raise ValueError("this conforming interface requires equal GLL degrees")
        # Select only interface facets on the integration mesh. In this version
        # intersect_measures must use 'everywhere' on the other mesh.
        surface = fd.Measure(
            "ds", domain=meshes.solid, subdomain_id=meshes.interface_id,
            intersect_measures=[fd.ds(domain=meshes.fluid)],
            metadata={"quadrature_rule": gll_quadrature(acoustic.degree, 2)},
        )
        self.matrix = fd.assemble(
            -fd.TestFunction(acoustic.space)
            * fd.dot(fd.TrialFunction(elastic.space), fd.FacetNormal(meshes.solid))
            * surface
        )

    def fluid_load(self, displacement, load):
        with displacement.dat.vec_ro as source, load.dat.vec_wo as result:
            self.matrix.petscmat.mult(source, result)

    def solid_load(self, pressure, load):
        with pressure.dat.vec_ro as source, load.dat.vec_wo as result:
            self.matrix.petscmat.multTranspose(source, result)
