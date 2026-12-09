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
                [0, 1, 2],
                [0, 2, 3],
                [0, 1, 3],
                [1, 2, 3],
            ],
        )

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
            self._oriented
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
        self._check_triangulation(triangulation["triangles"])
        return triangulation

    def _check_triangulation(self, triangles, stacklevel=2):
        oriented = True
        if triangles.size > 0:
            n = triangles.max() + 1
            directed_bond = np.concatenate(
                [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
            )

            sorted_bond = np.sort(directed_bond, axis=1)
            sorted_bond_label = sorted_bond[:, 0] * n + sorted_bond[:, 1]
            _, sbcounts = np.unique(sorted_bond_label, return_counts=True)
            if (sbcounts > 2).any():
                raise ValueError(
                    f"Mesh triangulation has {np.count_nonzero(sbcounts > 2)} "
                    "non-manifold edges (shared by more than two triangles)."
                )

            directed_bond_label = directed_bond[:, 0] * n + directed_bond[:, 1]
            _, dbinv, dbcounts = np.unique(
                directed_bond_label, return_inverse=True, return_counts=True
            )
            if (dbcounts[dbinv] > 1).any():
                oriented = False
                warnings.warn(
                    "Mesh triangulation is not consistently oriented: "
                    "Neighboring triangles must traverse their shared edge in "
                    "opposite directions. Volume conservation potentials and "
                    "Helfrich bending potentials might give wrong results.",
                    UserWarning,
                    stacklevel=stacklevel,
                )

        self._oriented = oriented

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

    def create_dynamical_bonding_updater(self, trigger, kT, forces=[]):
        r"""Create a dynamical bonding updater for this mesh.

        Args:
            trigger (hoomd.trigger.trigger_like): Select the timesteps to triger bond
                flip attempt.

            kT (float): Temperature of the simulation :math:`[\mathrm{energy}]`.

            forces (Sequence[hoomd.md.mesh.MeshPotential]): Sequence of mesh
              potentials applied to the updater. The default value of ``None``
              initializes an empty list.

        Returns:
            hoomd.md.update.MeshDynamicalBonding:
                The dynamical bonding updater.
        """
        return hoomd.md.update.MeshDynamicalBonding(trigger, self, kT, forces)


__all__ = ["Mesh"]
