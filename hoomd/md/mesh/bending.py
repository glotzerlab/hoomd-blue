# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

r"""Mesh bending force classes apply a force and virial to every mesh vertex
particle based on the local curvature :math:`K` of the given mesh triangulation.

.. math::

    U_\mathrm{mesh bending} = \sum_{j \in \mathrm{mesh}}
    U_{j}(K(\mathbf{r}_j))

The curvature at each vertex particle :math:`j` is determined at its position
:math:`\mathbf{r}_j`.

See Also:
   See the documentation in `hoomd.mesh.Mesh` for more information on the
   initialization of the mesh object.

For example:

.. code-block:: python

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(
        type_ids=[0, 0, 0, 0],
        triangles=[[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]],
    )

.. invisible-code-block: python

    assert mesh.is_oriented

    simulation = hoomd.Simulation(device=hoomd.device.CPU())
    snapshot = hoomd.Snapshot(simulation.device.communicator)
    if snapshot.communicator.rank == 0:
        snapshot.configuration.box = [5, 5, 5, 0, 0, 0]
        snapshot.particles.N = 4
        snapshot.particles.types = ["A"]
        snapshot.particles.position[:] = [
            [0.1, 0.1, 0.1],
            [1.1, 0.1, 0.1],
            [0.1, 1.1, 0.1],
            [0.1, 0.1, 1.1],
        ]
    simulation.create_state_from_snapshot(snapshot)
"""

from hoomd.md.mesh.potential import MeshPotential
from hoomd.logging import log
from hoomd.data.typeparam import TypeParameter
from hoomd.data.parameterdicts import TypeParameterDict
import inspect


class BendingRigidity(MeshPotential):
    r"""Bending potential.

    Args:
        mesh (`hoomd.mesh.Mesh`): Mesh data structure constraint.

    `BendingRigidity` specifies a bending energy applied to
    all mesh triangles in ``mesh``.

    .. math::

        U(i) = \frac{1}{2} k \sum_{j \in \mathrm{Neigh}(i)}
        ( 1 - cos(\theta_{ij}))

    with :math:`\theta_{ij}` is the angle between the two normal
    directors of the bordering triangles of bond :math:`i` and :math:`j`.

    .. rubric:: Example:

    .. code-block:: python

        bending_potential = hoomd.md.mesh.bending.BendingRigidity(mesh)
        bending_potential.params["mesh"] = dict(k=10.0)

    {inherited}

    **Members defined in** `BendingRigidity`:

    Attributes:
        params (TypeParameter[``mesh name``,dict]):
            The parameter of the bending energy for the defined mesh.
            The mesh type name defaults to "mesh". The dictionary has
            the following keys:

            * ``k`` (`float`, **required**) - bending stiffness
              :math:`[\mathrm{energy}]`
    """

    _cpp_class_name = "BendingRigidityMeshForceCompute"
    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(MeshPotential._doc_inherited)
    )

    def __init__(self, mesh):
        params = TypeParameter(
            "params", "types", TypeParameterDict(k=float, len_keys=1)
        )
        self._add_typeparam(params)

        super().__init__(mesh)


class Helfrich(MeshPotential):
    r"""Helfrich bending potential with spontaneous curvature.

    Args:
        mesh (:py:mod:`hoomd.mesh.Mesh`): Mesh data structure constraint.

    `Helfrich` specifies a Helfrich bending energy with a spontaneous
    mean curvature :math:`H_0` applied to all particles within the mesh.

    .. math::

        U(i) = \frac{1}{2} k \, \sigma_i \left( 2 H_i - 2 H_0 \right)^2
        = \frac{k}{2 \sigma_i} \left( s_i \left| \boldsymbol{\sigma}'_i \right|
        - 2 H_0 \sigma_i \right)^2

    with the signed mean curvature :math:`H_i = s_i \left| \boldsymbol{\sigma}'_i
    \right| / (2 \sigma_i)`, the vector :math:`\boldsymbol{\sigma}'_i
    = \sum_{j \in \mathrm{Neigh}(i)} \hat{\sigma}_{ij} (\mathbf{r}_i -
    \mathbf{r}_j)`, the area of the dual cell of vertex i
    :math:`\sigma_i = \frac{1}{4} \sum_{j \in \mathrm{Neigh}(i)}
    \hat{\sigma}_{ij} r_{ij}^2` and the weights :math:`\hat{\sigma}_{ij}
    = (\cot\theta_1 + \cot\theta_2)/2` with the angles :math:`\theta_1`
    and :math:`\theta_2` opposite to the shared bond of vertex :math:`i`
    and :math:`j`. The sign factor :math:`s_i` is :math:`-1` when
    :math:`\boldsymbol{\sigma}'_i \cdot \mathbf{n}_i < 0` and :math:`+1`
    otherwise.

    The vertex normal :math:`\mathbf{n}_i` sums contributions from edges
    incident to :math:`i` that are shared by two triangles. Each edge contributes
    the average of its two triangle normals. For a triangle :math:`(a, b, c)`,
    the normal is :math:`(\mathbf{r}_c - \mathbf{r}_a) \times
    (\mathbf{r}_b - \mathbf{r}_a)` and has a magnitude equal to twice the area
    of the triangle. On a closed mesh, this counts each triangle adjacent to
    :math:`i` once.

    For a closed mesh oriented to a positive signed volume, the triangle normals
    point outward and convex regions (such as a sphere) have a positive mean
    curvature :math:`H_i > 0`. Reversing the orientation flips the sign of
    :math:`H_i`, so choose the sign of :math:`H_0` to match the orientation of
    the mesh.

    Note:
        `Helfrich` requires an oriented mesh. Use `hoomd.mesh.Mesh.orient` to make sure
        the triangulation is oriented. ``mesh.orient(positions)`` orients every closed
        component to a positive volume (the same convention as
        `hoomd.md.mesh.conservation.Volume`), and ``mesh.orient(positions,
        reverse=True)`` selects the opposite sign of the curvature. Take care when
        editing triangles directly.

    See Also:
        * `Gompper and Kroll 1996 <https://doi.org/10.1051/jp1:1996246>`__
        * `Helfrich 1973 <https://doi.org/10.1515/znc-1973-11-1209>`__

    .. rubric:: Example:

    .. code-block:: python

        helfrich_potential = hoomd.md.mesh.bending.Helfrich(mesh)
        helfrich_potential.params["A"] = dict(k=10.0, H0=0.5)
        simulation.operations.integrator = hoomd.md.Integrator(
            dt=0.005, forces=[helfrich_potential]
        )
        simulation.run(0)

    {inherited}

    **Members defined in** `Helfrich`:

    Attributes:
        params (TypeParameter[``particle type``, dict]):
            The parameters of the Helfrich energy for each particle type.
            The dictionary has the following keys:

            * ``k`` (`float`, **required**) - bending stiffness
              :math:`[\mathrm{energy}]`
            * ``H0`` (`float`, *optional*) - spontaneous mean curvature
              :math:`[\mathrm{length}^{-1}]` (default: 0.0)

    """

    _cpp_class_name = "HelfrichMeshForceCompute"
    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(MeshPotential._doc_inherited)
    )

    def __init__(self, mesh):
        params = TypeParameter(
            "params", "particle_types", TypeParameterDict(k=float, H0=0.0, len_keys=1)
        )
        self._add_typeparam(params)

        super().__init__(mesh)

    def _apply_typeparam_dict(self, cpp_obj, simulation):
        super(MeshPotential, self)._apply_typeparam_dict(cpp_obj, simulation)

    @log(category="particle", requires_run=True)
    def curvatures(self):
        """(*N_particles*, ) `numpy.ndarray` of ``float``: \
        Mean curvature at each particle :math:`[\\mathrm{length^{-1}}]`.

        Attention:
            In MPI parallel execution, the array is available on rank 0 only.
            `curvatures` is `None` on ranks >= 1.
        """
        self._cpp_obj.compute(self._simulation.timestep)
        return self._cpp_obj.getCurvatures()


__all__ = [
    "BendingRigidity",
    "Helfrich",
]
