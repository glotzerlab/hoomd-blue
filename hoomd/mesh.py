# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

"""The mesh data structure combines particles into a connected triangulated
network. The particles act as vertices of the triangulation and are
linked with their neighbors in both pairs via mesh bonds and triplets via
mesh triangles.

.. rubric:: Mesh triangles and mesh bonds

``Mesh.triangulation`` is a dictionary with a list of triangles that
constitutes the triangulation. Each triangle is defined by a triplet of
particle tags. For a given triangulation HOOMD-blue also constructs a
list of mesh bonds automatically. Each mesh bond is defined by a pair
of particle tags. The corresponding vertex particles share a common edge
in the triangulation.

.. rubric:: Mesh potentials

In MD simulations different bond potentials can be attached which connect
the vertex particles with a bond potential. The mesh data structure is
designed so that other potentials (like bending potentials or global
conservation potentials) can be implemented later.

See Also:
  See the documentation in `hoomd.md.mesh` for more information on how
  to apply potentials to the mesh object and in `hoomd.md.nlist` on
  adding mesh bond exceptions to the neighbor list.
"""

import hoomd
from hoomd import _hoomd
from hoomd.operation import _HOOMDBaseObject
from hoomd.data.parameterdicts import ParameterDict
from hoomd.data.typeconverter import OnlyIf, to_type_converter, NDArrayValidator
from hoomd.logging import log
import numpy as np
import warnings
from collections import deque


class Mesh(_HOOMDBaseObject):
    """Data structure combining multiple particles into a mesh.

    The mesh is defined by an array of triangles that make up a
    triangulated surface of particles. Each triangle consists of
    three particle tags and is assigned to a defined triangle
    type.

    .. rubric:: Example:

    .. code-block:: python

        mesh_obj = hoomd.mesh.Mesh()
        mesh_obj.types = ["mesh"]
        mesh_obj.triangulation = dict(
            type_ids=[0, 0, 0, 0],
            triangles=[
                [0, 2, 1],
                [0, 3, 2],
                [0, 1, 3],
                [1, 2, 3],
            ],
        )

    .. invisible-code-block: python

        assert mesh_obj.is_oriented

    .. py:attribute:: types

        Names of the triangle types.

        Type: `list` [`str`]

    .. py:attribute:: triangulation

        The mesh triangulation. The dictionary has the following keys:

        * ``type_ids`` ((*N*) `numpy.ndarray` of ``uint32``): List of
           triangle type ids.
        * ``triangles`` ((*N*, 3) `numpy.ndarray` of ``uint32``): List
          of triplets of particle tags which encodes the triangulation
          of the mesh structure.

        Type: `dict`
    """

    def __init__(self):
        self._oriented = True
        param_dict = ParameterDict(
            types=[str],
            triangulation=OnlyIf(
                to_type_converter(
                    {
                        "type_ids": NDArrayValidator(np.uint),
                        "triangles": NDArrayValidator(np.uint, shape=(None, 3)),
                    }
                ),
                postprocess=self._ensure_same_size,
            ),
        )

        param_dict["types"] = ["mesh"]
        param_dict["triangulation"] = dict(
            type_ids=np.zeros(0, dtype=int), triangles=np.zeros((0, 3), dtype=int)
        )

        self._param_dict.update(param_dict)

    def _attach_hook(self):
        self._cpp_obj = _hoomd.MeshDefinition(
            self._simulation.state._cpp_sys_def,
            len(self._param_dict["types"]),
            self._oriented,
        )

        self._cpp_obj.setTypes(list(self._param_dict["types"]))

        if hoomd.version.mpi_enabled:
            pdata = self._simulation.state._cpp_sys_def.getParticleData()
            decomposition = pdata.getDomainDecomposition()
            if decomposition is not None:
                self._simulation._system_communicator.addMeshDefinition(self._cpp_obj)

    def _ensure_same_size(self, triangulation):
        if triangulation is None:
            return None
        if len(triangulation["triangles"]) != len(triangulation["type_ids"]):
            raise ValueError("Number of type_ids do not match number of triangles.")
        self._check_manifold(triangulation["triangles"])
        return triangulation

    def _setattr_param(self, attr, value):
        super()._setattr_param(attr, value)
        if attr != "triangulation":
            return

        triangles = np.asarray(self._param_dict["triangulation"]["triangles"])
        self._oriented = self._is_consistently_oriented(triangles)
        if self._attached:
            self._cpp_obj.setOriented(self._oriented)

        if not self._oriented:
            # stacklevel 3 points to the user code that set the triangulation:
            # _setattr_param <- __setattr__ <- caller.
            warnings.warn(
                "Mesh triangulation is not consistently oriented: "
                "Neighboring triangles must traverse their shared edge in "
                "opposite directions.",
                UserWarning,
                stacklevel=3,
            )

    def _label_bonds(self, bonds, n):
        bond_label = bonds[:, 0] * n + bonds[:, 1]
        _, inv, counts = np.unique(bond_label, return_inverse=True, return_counts=True)
        return inv, counts

    @staticmethod
    def _directed_bonds(triangles):
        return np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        )

    def _check_manifold(self, triangles):
        if triangles.size == 0:
            return
        n = triangles.max() + 1
        undirected_bond = np.sort(self._directed_bonds(triangles), axis=1)
        _, counts = self._label_bonds(undirected_bond, n)
        if (counts > 2).any():
            raise ValueError(
                f"Mesh triangulation has {np.count_nonzero(counts > 2)} "
                "non-manifold edges (shared by more than two triangles)."
            )

    def _is_consistently_oriented(self, triangles):
        if triangles.size == 0:
            return True
        n = triangles.max() + 1
        _, counts = self._label_bonds(self._directed_bonds(triangles), n)
        return not (counts > 1).any()

    @log(category="sequence", requires_run=True)
    def type_ids(self):
        """((*N*) `numpy.ndarray` of ``uint32``): Triangle type ids."""
        return self.triangulation["type_ids"]

    @log(category="sequence", requires_run=True)
    def triangles(self):
        """((*N*, 3) `numpy.ndarray` of ``uint32``): Mesh triangulation.

        A list of triplets of particle tags which encodes the
        triangulation of the mesh structure.
        """
        return self.triangulation["triangles"]

    @log(category="sequence", requires_run=True)
    def bonds(self):
        """((*N*, 2) `numpy.ndarray` of ``uint32``): Mesh bonds.

        A list of tuples of particle ids which encodes the
        bonds within the mesh structure.
        """
        return self._cpp_obj.getBondData().group

    @property
    def size(self):
        """(int): Number of triangles in the mesh."""
        if self._attached:
            return self._cpp_obj.getSize()
        if self.triangulation is None:
            return 0
        return len(self.triangulation["triangles"])

    @property
    def is_oriented(self):
        """(bool): Whether the triangulation is consistently oriented."""
        if self._attached:
            return self._cpp_obj.isOriented()
        return self._oriented

    def orient(self, positions=None, reverse=False):
        """Orient the triangles consistently.

        Reverses the vertex order of triangles whose orientation conflicts
        with that of their neighbors, so that neighboring triangles traverse
        their shared edge in opposite directions. This is done for every
        connected component separately.

        Without ``positions``, the first triangle (lowest index) of every
        component keeps its orientation and all other triangles are oriented
        to match it.

        With ``positions``, the volume enclosed by every closed component is
        computed and the component
        is oriented such that its volume is positive. Components with a
        boundary enclose no volume. They are oriented according to their
        first triangle.

        Args:
            positions ((*N*, 3) `numpy.ndarray` of ``float``): Positions of
                the mesh vertices, indexed by particle tag. They must not be
                wrapped across periodic boundaries. `None` orients according
                to the first triangle of each component.
            reverse (bool): If `True`, use the opposite orientation: without
                ``positions`` the reverse of the first triangle of each
                component, with ``positions`` negative volumes.
        """
        triangulation = self.triangulation
        triangles = np.array(triangulation["triangles"])
        type_ids = np.array(triangulation["type_ids"])

        n_tri = len(triangles)
        if n_tri == 0:
            return

        n = triangles.max() + 1
        directed_bond = np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        )
        triangle_of_edge = np.tile(np.arange(n_tri), 3)
        is_ascending_edge = directed_bond[:, 0] < directed_bond[:, 1]

        bond_inv, bond_counts = self._label_bonds(np.sort(directed_bond, axis=1), n)

        on_boundary = np.zeros(n_tri, dtype=bool)
        on_boundary[triangle_of_edge[bond_counts[bond_inv] == 1]] = True

        ordered_bond = np.argsort(bond_inv)
        starts = (np.cumsum(bond_counts) - bond_counts)[bond_counts == 2]
        first, second = ordered_bond[starts], ordered_bond[starts + 1]
        tri_a, tri_b = triangle_of_edge[first], triangle_of_edge[second]
        same_direction = is_ascending_edge[first] == is_ascending_edge[second]

        source = np.concatenate([tri_a, tri_b])
        target = np.concatenate([tri_b, tri_a])
        conflict = np.concatenate([same_direction, same_direction])
        by_source = np.argsort(source)
        target = target[by_source]
        conflict = conflict[by_source]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(source, minlength=n_tri))])

        flip = [False] * n_tri
        visited = [False] * n_tri
        labels = [0] * n_tri
        first_triangles = []
        for idx in range(n_tri):
            if visited[idx]:
                continue
            visited[idx] = True
            labels[idx] = len(first_triangles)
            first_triangles.append(idx)
            queue = deque([idx])
            while queue:
                t = queue.popleft()
                for k in range(indptr[t], indptr[t + 1]):
                    neighbor = target[k]
                    needed = conflict[k] != flip[t]
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        labels[neighbor] = labels[t]
                        flip[neighbor] = needed
                        queue.append(neighbor)
                    elif flip[neighbor] != needed:
                        raise ValueError(
                            "Mesh triangulation is not orientable (the surface "
                            "contains a Moebius-like twist)."
                        )

        flip = np.array(flip)
        labels = np.array(labels)

        if positions is None:
            if reverse:
                flip = ~flip
        else:
            positions = np.asarray(positions, dtype=float)
            if positions.ndim != 2 or positions.shape[1] != 3:
                raise ValueError("positions must have shape (N, 3).")
            if triangles.max() >= len(positions):
                raise ValueError("positions does not contain all mesh vertices.")

            n_components = len(first_triangles)
            closed = (
                np.bincount(labels, weights=on_boundary, minlength=n_components) == 0
            )
            oriented = triangles.copy()
            oriented[flip] = oriented[flip][:, [0, 2, 1]]

            # Use a nearby origin for each component to reduce cancellation.
            origins = positions[triangles[first_triangles, 0]][labels]
            a, b, c = (positions[oriented[:, i]] - origins for i in range(3))
            volumes = np.einsum("ij,ij->i", np.cross(c, b), a) / 6.0
            volumes = np.bincount(labels, weights=volumes, minlength=n_components)

            wrong_sign = volumes > 0 if reverse else volumes < 0
            flip_component = (closed & wrong_sign) | (~closed & reverse)
            flip = flip ^ flip_component[labels]

            if not closed.all():
                warnings.warn(
                    f"{np.count_nonzero(~closed)} mesh component(s) are not "
                    "closed and enclose no volume. They are oriented "
                    "according to their first triangle.",
                    UserWarning,
                )

        triangles[flip] = triangles[flip][:, [0, 2, 1]]
        self.triangulation = dict(type_ids=type_ids, triangles=triangles)

    def create_dynamical_bonding_updater(
        self,
        trigger,
        kT,
        forces=[],
        rounds_per_bond=3,
        selection_fraction=0.025,
    ):
        r"""Create a dynamical bonding updater for this mesh.

        Args:
            trigger (hoomd.trigger.trigger_like): Select the timesteps to triger bond
                flip attempt.

            kT (float): Temperature of the simulation :math:`[\mathrm{energy}]`.

            forces (Sequence[hoomd.md.mesh.MeshPotential]): Sequence of mesh
              potentials applied to the updater. The default value of ``None``
              initializes an empty list.

            rounds_per_bond (int): Number of times each bond is selected on
              average in one update.

            selection_fraction (float): Fraction of the bonds selected in each
              round.

        Returns:
            hoomd.md.update.MeshDynamicalBonding:
                The dynamical bonding updater.
        """
        return hoomd.md.update.MeshDynamicalBonding(
            trigger, self, kT, forces, rounds_per_bond, selection_fraction
        )


__all__ = ["Mesh"]
