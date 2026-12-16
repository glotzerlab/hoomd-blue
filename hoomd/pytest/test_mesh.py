# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

import hoomd
from hoomd.mesh import Mesh
import numpy
import pytest
import warnings
from hoomd.error import DataAccessError, MutabilityError


@pytest.fixture(scope="session")
def mesh_snapshot_factory(device):
    def make_snapshot(d=1.0, phi_deg=45, particle_types=["A"], L=20):
        phi_rad = phi_deg * (numpy.pi / 180)
        # the central particles are along the x-axis, so phi is determined from
        # the angle in the yz plane.

        s = hoomd.Snapshot(device.communicator)
        N = 4
        if s.communicator.rank == 0:
            box = [L, L, L, 0, 0, 0]
            s.configuration.box = box
            s.particles.N = N
            s.particles.types = particle_types
            # shift particle positions slightly in z so MPI tests pass
            s.particles.position[:] = [
                [0.0, d * numpy.cos(phi_rad / 2), d * numpy.sin(phi_rad / 2) + 0.1],
                [0.0, 0.0, 0.1],
                [d, 0.0, 0.1],
                [d, d * numpy.cos(phi_rad / 2), -d * numpy.sin(phi_rad / 2) + 0.1],
            ]

        return s

    return make_snapshot


def test_empty_mesh(simulation_factory, two_particle_snapshot_factory):
    sim = simulation_factory(two_particle_snapshot_factory(d=2.0))
    mesh = Mesh()

    assert mesh.size == 0
    assert mesh.types[0] == "mesh"
    assert len(mesh.triangulation["triangles"]) == 0
    assert len(mesh.triangulation["type_ids"]) == 0
    with pytest.raises(DataAccessError):
        mesh.bonds
    with pytest.raises(DataAccessError):
        mesh.triangles
    with pytest.raises(DataAccessError):
        mesh.type_ids

    mesh._attach(sim)

    assert mesh.size == 0
    assert mesh.types[0] == "mesh"
    assert len(mesh.triangulation["triangles"]) == 0
    assert len(mesh.triangulation["type_ids"]) == 0
    assert len(mesh.triangles) == 0
    assert len(mesh.bonds) == 0
    assert len(mesh.type_ids) == 0


def test_mesh_setter():
    mesh = Mesh()

    mesh.types = ["vesicle", "patch"]
    assert mesh.types == ["vesicle", "patch"]

    mesh_type_ids = numpy.array([0, 1])

    mesh_triangles = numpy.array([[0, 1, 2], [2, 1, 3]])

    with pytest.raises(ValueError):
        mesh.triangulation = dict(type_ids=[0], triangles=mesh_triangles)

    mesh.triangulation = dict(type_ids=mesh_type_ids, triangles=mesh_triangles)

    assert mesh.size == 2
    assert numpy.array_equal(mesh.triangulation["triangles"], mesh_triangles)
    assert numpy.array_equal(mesh.triangulation["type_ids"], mesh_type_ids)
    assert mesh.is_oriented


def test_mesh_setter_attached(simulation_factory, mesh_snapshot_factory):
    sim = simulation_factory(mesh_snapshot_factory(d=0.969, L=5))
    mesh = Mesh()

    mesh._attach(sim)

    with pytest.raises(MutabilityError):
        mesh.types = ["vesicle"]
    with pytest.raises(AttributeError):
        mesh.size = 3

    mesh_type_ids = numpy.array([0, 0])

    mesh_triangles = numpy.array([[0, 1, 2], [2, 1, 3]])

    with pytest.raises(ValueError):
        mesh.triangulation = dict(type_ids=[0], triangles=mesh_triangles)

    mesh.triangulation = dict(type_ids=mesh_type_ids, triangles=mesh_triangles)

    assert mesh.size == 2
    assert numpy.array_equal(mesh.triangulation["triangles"], mesh_triangles)
    assert numpy.array_equal(mesh.triangulation["type_ids"], mesh_type_ids)
    assert numpy.array_equal(mesh.triangles, mesh_triangles)
    assert numpy.array_equal(mesh.type_ids, mesh_type_ids)
    assert numpy.array_equal(
        mesh.bonds, numpy.array([[0, 1], [1, 2], [0, 2], [1, 3], [2, 3]])
    )
    assert mesh.is_oriented


def test_mesh_setter_not_oriented_attached(simulation_factory, mesh_snapshot_factory):
    sim = simulation_factory(mesh_snapshot_factory(d=0.969, L=5))
    mesh = Mesh()

    mesh._attach(sim)

    with pytest.raises(MutabilityError):
        mesh.types = ["vesicle"]
    with pytest.raises(AttributeError):
        mesh.size = 3

    mesh_type_ids = numpy.array([0, 0])

    mesh_triangles = numpy.array([[0, 1, 2], [2, 3, 1]])

    with pytest.warns(UserWarning):
        mesh.triangulation = dict(type_ids=mesh_type_ids, triangles=mesh_triangles)

    assert mesh.size == 2
    assert numpy.array_equal(mesh.triangulation["triangles"], mesh_triangles)
    assert numpy.array_equal(mesh.triangulation["type_ids"], mesh_type_ids)
    assert numpy.array_equal(mesh.triangles, mesh_triangles)
    assert numpy.array_equal(mesh.type_ids, mesh_type_ids)
    assert numpy.array_equal(
        mesh.bonds, numpy.array([[0, 1], [1, 2], [0, 2], [2, 3], [1, 3]])
    )
    assert not mesh.is_oriented


def test_mesh_not_oriented_warning():
    mesh = Mesh()

    mesh_type_ids = numpy.array([0, 0, 0, 0])

    mesh_triangles = numpy.array([[0, 2, 1], [0, 1, 3], [2, 1, 3], [0, 3, 2]])

    with pytest.warns(UserWarning):
        mesh.triangulation = dict(type_ids=mesh_type_ids, triangles=mesh_triangles)

    # the triangulation is still set
    assert mesh.size == 4
    assert not mesh.is_oriented


def test_mesh_non_manifold_error():
    mesh = Mesh()

    mesh_type_ids = numpy.array([0, 0, 0, 0, 0])

    mesh_triangles = numpy.array(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2], [0, 1, 2]]
    )

    with pytest.raises(ValueError):
        mesh.triangulation = dict(type_ids=mesh_type_ids, triangles=mesh_triangles)

    assert mesh.size == 0


def _make_mesh(triangles):
    """Make a mesh without the orientation warning in the output."""
    triangles = numpy.asarray(triangles)
    mesh = Mesh()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mesh.triangulation = dict(
            type_ids=numpy.zeros(len(triangles), dtype=int), triangles=triangles
        )
    return mesh


def _is_consistent(triangles):
    triangles = numpy.asarray(triangles, dtype=numpy.int64)
    edges = numpy.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    return len(numpy.unique(edges, axis=0)) == len(edges)


def _volume(triangles, positions):
    """Volume with the convention of the mesh volume potential."""
    a, b, c = (positions[numpy.asarray(triangles)[:, i]] for i in range(3))
    return numpy.sum(numpy.einsum("ij,ij->i", numpy.cross(c, b), a)) / 6.0


def test_orient_oriented_mesh_unchanged():
    tetrahedron = numpy.array([[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]])
    mesh = _make_mesh(tetrahedron)
    assert mesh.is_oriented

    mesh.orient()

    assert numpy.array_equal(mesh.triangulation["triangles"], tetrahedron)
    assert mesh.is_oriented


def test_orient_flipped_triangle():
    not_oriented_tetrahedron = numpy.array([[2, 1, 0], [1, 0, 3], [2, 0, 3], [1, 2, 3]])
    tetrahedron = numpy.array([[2, 1, 0], [1, 3, 0], [2, 0, 3], [1, 2, 3]])
    mesh = _make_mesh(not_oriented_tetrahedron)
    assert not mesh.is_oriented

    mesh.orient()

    assert mesh.is_oriented
    assert _is_consistent(mesh.triangulation["triangles"])
    assert numpy.array_equal(mesh.triangulation["triangles"], tetrahedron)

    mesh.orient(reverse=True)

    assert mesh.is_oriented
    assert _is_consistent(mesh.triangulation["triangles"])
    assert numpy.array_equal(mesh.triangulation["triangles"], tetrahedron[:, [0, 2, 1]])


def test_orient_disconnected_components():
    not_oriented_triangles = numpy.array(
        [
            [2, 1, 0],
            [1, 0, 3],
            [2, 0, 3],
            [1, 2, 3],
            [5, 6, 4],
            [4, 5, 7],
            [6, 4, 7],
            [6, 5, 7],
        ]
    )
    triangles = numpy.array(
        [
            [2, 1, 0],
            [1, 3, 0],
            [2, 0, 3],
            [1, 2, 3],
            [5, 6, 4],
            [4, 7, 5],
            [6, 7, 4],
            [6, 5, 7],
        ]
    )
    mesh = _make_mesh(not_oriented_triangles)
    assert not mesh.is_oriented

    mesh.orient()

    assert mesh.is_oriented
    assert _is_consistent(mesh.triangulation["triangles"])

    print(mesh.triangulation["triangles"], not_oriented_triangles)
    assert numpy.array_equal(mesh.triangulation["triangles"], triangles)

    mesh.orient(reverse=True)

    assert mesh.is_oriented
    assert _is_consistent(mesh.triangulation["triangles"])
    assert numpy.array_equal(mesh.triangulation["triangles"], triangles[:, [0, 2, 1]])


def test_orient_not_orientable():
    # five vertex triangulation of a Moebius strip
    moebius = numpy.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 0], [4, 0, 1]])
    mesh = _make_mesh(moebius)

    with pytest.raises(ValueError):
        mesh.orient()


def test_orient_attached(simulation_factory, mesh_snapshot_factory):
    sim = simulation_factory(mesh_snapshot_factory(d=0.969, L=5))
    mesh = Mesh()
    mesh._attach(sim)

    tetrahedron = numpy.array([[2, 1, 0], [0, 3, 1], [0, 2, 3], [1, 2, 3]])

    with pytest.warns(UserWarning):
        mesh.triangulation = dict(
            type_ids=numpy.zeros(4, dtype=int), triangles=tetrahedron
        )
    assert not mesh.is_oriented

    mesh.orient()

    assert mesh.is_oriented
    assert _is_consistent(mesh.triangles)
    assert mesh.size == 4


def test_orient_via_positions():
    non_oriented_tetrahedron = numpy.array([[1, 2, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]])
    tetrahedron = numpy.array([[1, 0, 2], [0, 1, 3], [2, 0, 3], [1, 2, 3]])
    tetrahedron_positions = 0.5 * numpy.array(
        [
            [1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [-1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [0.0, 1.0, 1.0 / numpy.sqrt(2.0)],
            [0.0, -1.0, 1.0 / numpy.sqrt(2.0)],
        ]
    )
    mesh = _make_mesh(non_oriented_tetrahedron)
    assert not mesh.is_oriented
    volume_orig = _volume(non_oriented_tetrahedron, tetrahedron_positions)

    mesh.orient(positions=tetrahedron_positions)

    triangles = mesh.triangulation["triangles"]
    assert mesh.is_oriented
    volume_new = _volume(triangles, tetrahedron_positions)
    assert volume_new > 0
    assert volume_new > volume_orig
    assert numpy.array_equal(triangles, tetrahedron)

    mesh.orient(positions=tetrahedron_positions, reverse=True)

    print(volume_new, volume_orig)

    triangles_flip = mesh.triangulation["triangles"]
    assert mesh.is_oriented
    assert _volume(triangles_flip, tetrahedron_positions) == -volume_new
    assert numpy.array_equal(triangles, triangles_flip[:, [0, 2, 1]])


def test_orient_positions_disconnected_components():
    tetrahedron_positions = 0.5 * numpy.array(
        [
            [1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [-1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [0.0, 1.0, 1.0 / numpy.sqrt(2.0)],
            [0.0, -1.0, 1.0 / numpy.sqrt(2.0)],
        ]
    )
    triangles = numpy.vstack(
        [
            [1, 2, 0],
            [0, 1, 3],
            [2, 0, 3],
            [1, 2, 3],
            [6, 5, 4],
            [4, 5, 7],
            [6, 7, 4],
            [5, 6, 7],
        ]
    )
    positions = numpy.vstack([tetrahedron_positions, tetrahedron_positions + 10.0])
    mesh = _make_mesh(triangles)

    mesh.orient(positions=positions)

    oriented = mesh.triangulation["triangles"]
    assert mesh.is_oriented
    assert _volume(oriented[:4], positions) > 0
    assert _volume(oriented[4:], positions) > 0

    mesh.orient(positions=positions, reverse=True)

    oriented_flip = mesh.triangulation["triangles"]
    assert _volume(oriented_flip[:4], positions) < 0
    assert _volume(oriented_flip[4:], positions) < 0
    assert numpy.array_equal(oriented, oriented_flip[:, [0, 2, 1]])


def test_orient_positions_open_component_warning():
    tetrahedron = numpy.array([[1, 2, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]])
    strip = numpy.array([[4, 5, 6], [4, 5, 7]])
    triangles = numpy.vstack([tetrahedron, strip])
    tetrahedron_positions = 0.5 * numpy.array(
        [
            [1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [-1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [0.0, 1.0, 1.0 / numpy.sqrt(2.0)],
            [0.0, -1.0, 1.0 / numpy.sqrt(2.0)],
        ]
    )
    positions = numpy.vstack([tetrahedron_positions, tetrahedron_positions + 10.0])
    mesh = _make_mesh(triangles)

    with pytest.warns(UserWarning):
        mesh.orient(positions=positions)


def test_orient_position_errors():
    tetrahedron = numpy.array([[1, 2, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]])
    tetrahedron_positions = 0.5 * numpy.array(
        [
            [1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [-1.0, 0.0, -1.0 / numpy.sqrt(2.0)],
            [0.0, 1.0, 1.0 / numpy.sqrt(2.0)],
            [0.0, -1.0, 1.0 / numpy.sqrt(2.0)],
        ]
    )
    mesh = _make_mesh(tetrahedron)

    with pytest.raises(ValueError):
        mesh.orient(positions=numpy.zeros((4, 2)))
    with pytest.raises(ValueError):
        mesh.orient(positions=numpy.zeros(12))
    with pytest.raises(ValueError):
        mesh.orient(positions=tetrahedron_positions[:3])
