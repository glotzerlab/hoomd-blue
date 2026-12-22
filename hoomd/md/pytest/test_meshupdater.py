# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

import hoomd
import pytest
import numpy as np


def test_before_attaching():
    mesh = hoomd.mesh.Mesh()
    mesh_potential1 = hoomd.md.mesh.bond.Harmonic(mesh)
    mesh_potential1.params.default = dict(k=100, r0=1)

    mesh_potential2 = hoomd.md.mesh.conservation.TriangleArea(mesh)
    mesh_potential2.params.default = dict(k=100, A0=1)

    mdb = hoomd.md.update.MeshDynamicalBonding(10, mesh, 1, forces=[mesh_potential1])

    assert mdb.trigger == hoomd.trigger.Periodic(10)
    assert mdb.kT == 1
    assert mdb.mesh == mesh
    assert mdb.forces == [mesh_potential1]
    assert mdb.rounds_per_bond == 3
    assert mdb.selection_fraction == 0.025

    mdb.trigger = hoomd.trigger.Periodic(100)
    mdb.kT = 0.5
    mdb.rounds_per_bond = 5
    mdb.selection_fraction = 0.1
    mdb.forces.append(mesh_potential2)

    tree = hoomd.md.nlist.Cell(buffer=0.5)

    lj = hoomd.md.pair.LJ(tree, default_r_cut=2)
    lj.params.default = dict(epsilon=1, sigma=1)

    with pytest.raises(ValueError):
        mdb.forces.append(lj)

    assert mdb.trigger == hoomd.trigger.Periodic(100)
    assert mdb.kT == 0.5
    assert mdb.rounds_per_bond == 5
    assert mdb.selection_fraction == 0.1
    assert mdb.forces == [mesh_potential1, mesh_potential2]


def test_create_dynamical_bonding_updater():
    mesh = hoomd.mesh.Mesh()

    mdb = mesh.create_dynamical_bonding_updater(
        10, kT=1, rounds_per_bond=7, selection_fraction=0.2
    )

    assert mdb.mesh == mesh
    assert mdb.rounds_per_bond == 7
    assert mdb.selection_fraction == 0.2


@pytest.fixture(scope="session")
def local_snapshot_factory(device):
    def make_snapshot(d=0.0, particle_types=["A"], L=20):
        s = hoomd.Snapshot(device.communicator)
        N = 64
        if s.communicator.rank == 0:
            Lx = 8
            Ly = 4 * np.sqrt(3)
            box = [Lx, Ly, L, 0, 0, 0]
            s.configuration.box = box
            s.particles.N = N

            x = np.arange(-Lx / 2, Lx / 2, Lx / 8)
            y = np.arange(-Ly / 2, Ly / 2, Ly / 8)
            X, Y = np.meshgrid(x, y)

            # Offset every second row to create a triangular pattern
            X[1::2, :] += 0.5

            # Combine X and Y coordinates to define vertex positions
            base_positions = np.column_stack([X.flatten(), Y.flatten(), np.zeros(N)])

            base_positions[12, 2] = d
            base_positions[13, 2] = d

            # move particles slightly in direction of MPI decomposition which
            # varies by simulation dimension
            s.particles.position[:] = base_positions
            s.particles.types = particle_types
        return s

    return make_snapshot


def make_mesh(flip=True):
    row = 8
    N = row**2

    v_index = np.arange(N)
    vr_index = v_index + 1
    vr_index[row - 1 :: row] -= row

    e_index = np.repeat(v_index, 2).reshape(-1, 2)
    e_index[:, 0] += row
    e_index[:, 1] -= row
    e_index = e_index.reshape(row, -1, 2)
    e_index[1::2] += 1
    e_index[1::2, -1] -= row
    e_index = e_index.reshape(-1) % N

    v_index = np.repeat(v_index, 2)
    vr_index = np.repeat(vr_index, 2)
    vr_index[1::2] = e_index[1::2]
    e_index[1::2] = vr_index[0::2]

    triangles = np.column_stack([v_index, vr_index, e_index])

    if flip:
        triangles[24] = [12, 5, 21]
        triangles[25] = [13, 21, 5]
    else:
        triangles[24] = [5, 13, 12]
        triangles[25] = [21, 12, 13]

    return triangles


def test_after_attaching(local_snapshot_factory, simulation_factory):
    snap = local_snapshot_factory(d=0, L=20)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()

    mesh_potential1 = hoomd.md.mesh.bond.Harmonic(mesh)
    mesh_potential1.params.default = dict(k=100, r0=1)

    mesh_potential2 = hoomd.md.mesh.conservation.TriangleArea(mesh)
    mesh_potential2.params.default = dict(k=100, A0=1)

    mdb = hoomd.md.update.MeshDynamicalBonding(
        10,
        mesh,
        1,
        rounds_per_bond=4,
        selection_fraction=0.05,
        forces=[mesh_potential1],
    )
    sim.operations.updaters.append(mdb)

    sim.operations.integrator = hoomd.md.Integrator(dt=0.005)

    if sim.device.communicator.num_ranks > 1:
        with pytest.raises(NotImplementedError):
            sim.run(0)
    else:
        sim.run(0)

        assert mdb.trigger == hoomd.trigger.Periodic(10)
        assert mdb.kT == 1
        assert mdb.rounds_per_bond == 4
        assert mdb.selection_fraction == 0.05
        assert mdb.mesh == mesh
        assert mdb.forces == [mesh_potential1]

        mdb.trigger = hoomd.trigger.Periodic(100)
        mdb.kT = 0.5
        mdb.rounds_per_bond = 2
        mdb.selection_fraction = 0.5
        mdb.forces.append(mesh_potential2)

        with pytest.raises(hoomd.error.MutabilityError):
            mdb.mesh = hoomd.mesh.Mesh()

        assert mdb.trigger == hoomd.trigger.Periodic(100)
        assert mdb.kT == 0.5
        assert mdb.rounds_per_bond == 2
        assert mdb.selection_fraction == 0.5
        assert mdb.forces == [mesh_potential1, mesh_potential2]


def test_updating(local_snapshot_factory, simulation_factory):
    snap = local_snapshot_factory(d=0.0, L=20)
    sim = simulation_factory(snap)

    if sim.device.communicator.num_ranks > 1:
        pytest.skip("Cannot run MeshDynamicalBonding with MPI")

    mesh_triangle = make_mesh()

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(
        type_ids=[0] * len(mesh_triangle), triangles=mesh_triangle
    )

    mesh_potential = hoomd.md.mesh.bond.Harmonic(mesh)
    mesh_potential.params.default = dict(k=1, r0=1)

    integrator = hoomd.md.Integrator(dt=0.01)
    integrator.forces.append(mesh_potential)
    sim.operations.integrator = integrator

    sim.run(0)

    assert not np.isclose(mesh_potential.energy, 0)

    mdb = hoomd.md.update.MeshDynamicalBonding(
        hoomd.trigger.Periodic(1), mesh, kT=0.001, forces=[mesh_potential]
    )

    sim.operations += mdb

    sim.run(1)

    mesh_triangle = make_mesh(False)

    assert np.isclose(mesh_potential.energy, 0)

    assert np.array_equal(mesh.triangles, make_mesh(False))


@pytest.mark.parametrize("selection_fraction", [1.0 / 192, 0.025, 0.05])
def test_update_parameters(
    local_snapshot_factory, simulation_factory, selection_fraction
):
    snap = local_snapshot_factory(d=0.0, L=20)
    sim = simulation_factory(snap)

    if sim.device.communicator.num_ranks > 1:
        pytest.skip("Cannot run MeshDynamicalBonding with MPI")

    mesh_triangle = make_mesh()

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(
        type_ids=[0] * len(mesh_triangle), triangles=mesh_triangle
    )

    harmonic = hoomd.md.mesh.bond.Harmonic(mesh)
    harmonic.params.default = dict(k=1, r0=1)

    integrator = hoomd.md.Integrator(dt=0.0)
    integrator.forces.append(harmonic)
    sim.operations.integrator = integrator

    mdb = hoomd.md.update.MeshDynamicalBonding(
        hoomd.trigger.Periodic(1),
        mesh,
        kT=0.001,
        forces=[harmonic],
        rounds_per_bond=20,
        selection_fraction=selection_fraction,
    )
    sim.operations += mdb

    # the stretched bond is flipped back
    sim.run(5)
    assert np.isclose(harmonic.energy, 0)
    np.testing.assert_array_equal(mesh.triangles, make_mesh(False))


@pytest.mark.parametrize(
    "parameter, value",
    [
        ("rounds_per_bond", 0),
        ("rounds_per_bond", -1),
        ("rounds_per_bond", 1.5),
        ("selection_fraction", 0.0),
        ("selection_fraction", -0.2),
        ("selection_fraction", 1.1),
    ],
)
def test_invalid_parameters(parameter, value):
    mesh = hoomd.mesh.Mesh()

    with pytest.raises(hoomd.error.TypeConversionError):
        hoomd.md.update.MeshDynamicalBonding(10, mesh, 1, **{parameter: value})

    mdb = hoomd.md.update.MeshDynamicalBonding(10, mesh, 1)
    with pytest.raises(hoomd.error.TypeConversionError):
        setattr(mdb, parameter, value)

@pytest.mark.serial
def test_replace_attached_triangulation(local_snapshot_factory, simulation_factory):
    triangles = make_mesh()[:, [0, 2, 1]].copy()
    full = dict(type_ids=[0] * len(triangles), triangles=triangles)
    empty = dict(type_ids=[], triangles=np.empty((0, 3), dtype=int))
    for edit in ("before_attach", "reverse_after_attach", "grow_after_attach"):
        sim = simulation_factory(local_snapshot_factory())
        mesh = hoomd.mesh.Mesh()
        mesh.triangulation = empty if edit == "grow_after_attach" else full
        if edit == "before_attach":
            mesh.orient(reverse=True)

        harmonic = hoomd.md.mesh.bond.Harmonic(mesh)
        harmonic.params.default = dict(k=1, r0=1)
        sim.operations.integrator = hoomd.md.Integrator(dt=0.01, forces=[harmonic])
        sim.operations.updaters.append(
            mesh.create_dynamical_bonding_updater(1, kT=0.001, forces=[harmonic])
        )
        sim.run(0)

        if edit == "grow_after_attach":
            mesh.triangulation = full
        if edit != "before_attach":
            mesh.orient(reverse=True)
        sim.run(1)

        # The updater flips the stretched bond back to its equilibrium length.
        assert np.isclose(harmonic.energy, 0)
        if edit == "before_attach":
            expected = mesh.triangles.copy()
        else:
            np.testing.assert_array_equal(mesh.triangles, expected)
        if edit == "grow_after_attach":
            mesh.triangulation = empty
            sim.run(1)
            assert mesh.size == 0


_harmonic_arg_list = [(hoomd.md.mesh.bond.Harmonic, dict(k=30.0, r0=1.0))]
_FENE_arg_list = [
    (
        hoomd.md.mesh.bond.FENEWCA,
        dict(k=30.0, r0=2.0, epsilon=1.0, sigma=1.0, delta=0.0),
    )
]
_Tether_arg_list = [
    (hoomd.md.mesh.bond.Tether, dict(k_b=10, l_min=0.5, l_c1=0.9, l_c0=1.1, l_max=2.0))
]
_BendingRigidity_arg_list = [(hoomd.md.mesh.bending.BendingRigidity, dict(k=300.0))]
_Helfrich_arg_list = [
    (hoomd.md.mesh.bending.Helfrich, dict(k=100.0)),
    (hoomd.md.mesh.bending.Helfrich, dict(k=100.0, H0=0.5)),
    (hoomd.md.mesh.bending.Helfrich, dict(k=2000.0, H0=-1)),
]
_AreaConservation_arg_list = [
    (hoomd.md.mesh.conservation.Area, dict(k=100.0, A0=8 * np.sqrt(3)))
]
_TriangleAreaConservation_arg_list = [
    (hoomd.md.mesh.conservation.TriangleArea, dict(k=100.0, A0=np.sqrt(3) / 4))
]


def get_mesh_potential_and_args():
    return (
        _harmonic_arg_list
        + _FENE_arg_list
        + _Tether_arg_list
        + _AreaConservation_arg_list
        + _TriangleAreaConservation_arg_list
        + _BendingRigidity_arg_list
        + _Helfrich_arg_list
    )


@pytest.mark.parametrize(
    "mesh_potential_cls, potential_kwargs", get_mesh_potential_and_args()
)
def test_reduce_energy_one_peak(
    local_snapshot_factory, simulation_factory, mesh_potential_cls, potential_kwargs
):
    snap = local_snapshot_factory(d=0.5, L=20)
    sim = simulation_factory(snap)

    if sim.device.communicator.num_ranks > 1:
        pytest.skip("Cannot run MeshDynamicalBonding with MPI")

    mesh_triangle = make_mesh()

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(
        type_ids=[0] * len(mesh_triangle), triangles=mesh_triangle
    )

    mesh_potential = mesh_potential_cls(mesh)
    if issubclass(mesh_potential_cls, hoomd.md.mesh.bending.Helfrich):
        mesh_potential.params["A"] = potential_kwargs
    else:
        mesh_potential.params["mesh"] = potential_kwargs

    integrator = hoomd.md.Integrator(dt=0.01)
    integrator.forces.append(mesh_potential)
    sim.operations.integrator = integrator

    sim.run(0)

    energy = mesh_potential.energy

    mdb = hoomd.md.update.MeshDynamicalBonding(
        hoomd.trigger.Periodic(1), mesh, kT=0.001, forces=[mesh_potential]
    )

    sim.operations += mdb

    sim.run(1)

    assert mesh_potential.energy <= energy


_flip_potential_arg_list = (
    _TriangleAreaConservation_arg_list + _BendingRigidity_arg_list + _Helfrich_arg_list
)
_flip_cases = [
    (cls, kwargs, noise, seed)
    for cls, kwargs in _flip_potential_arg_list
    for seed, noise in [[1, 0.1], [2, 0.3], [3, 0.4]]
]


@pytest.mark.parametrize(
    "mesh_potential_cls, potential_kwargs, noise, seed", _flip_cases
)
def test_reduce_energy_irregular_mesh(
    local_snapshot_factory,
    simulation_factory,
    mesh_potential_cls,
    potential_kwargs,
    noise,
    seed,
):
    snap = local_snapshot_factory(d=0.0, L=20)

    if snap.communicator.rank == 0:
        rng = np.random.default_rng(seed)
        pos = snap.particles.position
        pos[:, 2] += rng.normal(scale=noise, size=len(pos))
        pos[:, :2] += rng.normal(scale=0.1 * noise, size=(len(pos), 2))
        box = snap.configuration.box
        pos[:, 0] -= box[0] * np.round(pos[:, 0] / box[0])
        pos[:, 1] -= box[1] * np.round(pos[:, 1] / box[1])
        snap.particles.position[:] = pos

    sim = simulation_factory(snap)

    if sim.device.communicator.num_ranks > 1:
        pytest.skip("Cannot run MeshDynamicalBonding with MPI")

    mesh_triangle = make_mesh()

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(
        type_ids=[0] * len(mesh_triangle), triangles=mesh_triangle
    )

    mesh_potential = mesh_potential_cls(mesh)
    if issubclass(mesh_potential_cls, hoomd.md.mesh.bending.Helfrich):
        mesh_potential.params["A"] = potential_kwargs
    else:
        mesh_potential.params["mesh"] = potential_kwargs

    integrator = hoomd.md.Integrator(dt=0.0)
    integrator.forces.append(mesh_potential)
    sim.operations.integrator = integrator

    sim.run(0)

    mdb = hoomd.md.update.MeshDynamicalBonding(
        hoomd.trigger.Periodic(1), mesh, kT=1e-9, forces=[mesh_potential]
    )
    sim.operations += mdb

    previous = mesh.triangles.tolist()
    flips = 0
    for _ in range(15):
        energy = mesh_potential.energy
        sim.run(1)
        assert mesh_potential.energy <= energy

        current = mesh.triangles
        # a flip changes the vertex sets of exactly two triangles
        changed = [set(a) != set(b) for a, b in zip(previous, current)]
        flips += sum(changed) // 2
        previous = current

    assert flips > 0


def test_pickling(local_snapshot_factory, simulation_factory):
    # don't add the rd_updater since operation_pickling_check will deal with
    # that.
    snap = local_snapshot_factory(d=0, L=20)
    sim = simulation_factory(snap)

    if sim.device.communicator.num_ranks > 1:
        pytest.skip("Cannot run MeshDynamicalBonding with MPI")

    mesh = hoomd.mesh.Mesh()

    mdb = hoomd.md.update.MeshDynamicalBonding(
        1, mesh, kT=0.001, rounds_per_bond=2, selection_fraction=0.1
    )

    hoomd.conftest.operation_pickling_check(mdb, sim)
