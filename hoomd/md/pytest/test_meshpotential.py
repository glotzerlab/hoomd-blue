# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

import hoomd
import pytest
import numpy as np

_harmonic_args = {"k": [30.0, 25.0, 20.0], "r0": [1.6, 1.7, 1.8]}
_harmonic_arg_list = [
    (hoomd.md.mesh.bond.Harmonic, dict(zip(_harmonic_args, val)))
    for val in zip(*_harmonic_args.values())
]

_FENE_args = {
    "k": [30.0, 25.0, 20.0],
    "r0": [1.6, 1.7, 1.8],
    "epsilon": [0.9, 1.0, 1.1],
    "sigma": [1.1, 1.0, 0.9],
    "delta": [0, 0, 0],
}
_FENE_arg_list = [
    (hoomd.md.mesh.bond.FENEWCA, dict(zip(_FENE_args, val)))
    for val in zip(*_FENE_args.values())
]

_Tether_args = {
    "k_b": [5.0, 6.0, 7.0],
    "l_min": [0.7, 0.8, 0.9],
    "l_c1": [0.9, 1.05, 1.1],
    "l_c0": [1.1, 1.1, 1.3],
    "l_max": [1.3, 1.3, 1.5],
}
_Tether_arg_list = [
    (hoomd.md.mesh.bond.Tether, dict(zip(_Tether_args, val)))
    for val in zip(*_Tether_args.values())
]

_BendingRigidity_args = {
    "k": [2.0, 10.0, 300.0],
}
_BendingRigidity_arg_list = [
    (hoomd.md.mesh.bending.BendingRigidity, dict(zip(_BendingRigidity_args, val)))
    for val in zip(*_BendingRigidity_args.values())
]
_Helfrich_args = {
    "k": [1.0, 20.0, 100.0, 1.0, 100.0],
    "H0": [0.0, 0.0, 0.0, 1.685235, 2.0],
}
_Helfrich_arg_list = [
    (hoomd.md.mesh.bending.Helfrich, dict(zip(_Helfrich_args, val)))
    for val in zip(*_Helfrich_args.values())
]


_AreaConservation_args = {
    "k": [1.0, 20.0, 100.0],
    "A0": [6 * np.sqrt(3), 5 * np.sqrt(3), 7 * np.sqrt(3)],
}
_AreaConservation_arg_list = [
    (hoomd.md.mesh.conservation.Area, dict(zip(_AreaConservation_args, val)))
    for val in zip(*_AreaConservation_args.values())
]
_TriangleAreaConservation_args = {
    "k": [1.0, 20.0, 100.0],
    "A0": [6 * np.sqrt(3) / 4, 5 * np.sqrt(3) / 4, 7 * np.sqrt(3) / 4],
}
_TriangleAreaConservation_arg_list = [
    (
        hoomd.md.mesh.conservation.TriangleArea,
        dict(zip(_TriangleAreaConservation_args, val)),
    )
    for val in zip(*_TriangleAreaConservation_args.values())
]

_Volume_args = {"k": [20.0, 50.0, 100.0], "V0": [0.107227, 1, 0.01]}
_Volume_arg_list = [
    (hoomd.md.mesh.conservation.Volume, dict(zip(_Volume_args, val)))
    for val in zip(*_Volume_args.values())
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
        + _Volume_arg_list
    )


def get_mesh_potential_args_forces_and_energies():
    harmonic_forces = [
        [
            [37.86, 0.0, -26.771063],
            [-37.86, 0.0, -26.771063],
            [0.0, 37.86, 26.771063],
            [0.0, -37.86, 26.771063],
        ],
        [
            [36.55, 0.0, -25.844753],
            [-36.55, 0.0, -25.844753],
            [0.0, 36.55, 25.844753],
            [0.0, -36.55, 25.844753],
        ],
        [
            [33.24, 0.0, -23.504229],
            [-33.24, 0.0, -23.504229],
            [0.0, 33.24, 23.504229],
            [0.0, -33.24, 23.504229],
        ],
    ]
    harmonic_energies = [35.83449, 40.077075, 41.43366]
    FENE_forces = [
        [
            [221.113071, 0.0, -156.350552],
            [-221.113071, 0.0, -156.350552],
            [0.0, 221.113071, 156.350552],
            [0.0, -221.113071, 156.350552],
        ],
        [
            [12.959825, 0.0, -9.16398],
            [-12.959825, 0.0, -9.16398],
            [0.0, 12.959825, 9.16398],
            [0.0, -12.959825, 9.16398],
        ],
        [
            [-44.644347, 0.0, 31.568321],
            [44.644347, 0.0, 31.568321],
            [0.0, -44.644347, -31.568321],
            [0.0, 44.644347, -31.568321],
        ],
    ]
    FENE_energies = [163.374213, 97.189301, 67.058202]
    Tether_forces = [
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [
            [0.048888, 0.0, -0.034569],
            [-0.048888, 0.0, -0.034569],
            [0.0, 0.048888, 0.034569],
            [0.0, -0.048888, 0.034569],
        ],
        [
            [7.144518, 0.0, -5.051937],
            [-7.144518, 0.0, -5.051937],
            [0.0, 7.144518, 5.051937],
            [0.0, -7.144518, 5.051937],
        ],
    ]
    Tether_energies = [0, 0.000926, 0.294561]

    BendingRigidity_forces = [
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ]
    BendingRigidity_energies = [8, 40, 1200]
    Helfrich_forces = [
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        [
            [-140.876624, 0.0, 99.614816],
            [140.876624, 0.0, 99.614816],
            [0.0, -140.876624, -99.614816],
            [0.0, 140.876624, -99.614816],
        ],
    ]
    Helfrich_energies = [9.237604, 184.752086, 923.760431, 0, 32.22625]

    AreaConservation_forces = [
        [
            [0.94380349, 0.0, -0.66736985],
            [-0.94380349, 0.0, -0.66736985],
            [0.0, 0.94380349, 0.66736985],
            [0, -0.94380349, 0.66736985],
        ],
        [
            [18.17566447, 0.0, -12.8521356],
            [-18.17566447, 0.0, -12.8521356],
            [0.0, 18.17566447, 12.8521356],
            [0.0, -18.17566447, 12.8521356],
        ],
        [
            [96.88179659, 0.0, -68.50577534],
            [-96.88179659, 0.0, -68.50577534],
            [0.0, 96.88179659, 68.50577534],
            [0.0, -96.88179659, 68.50577534],
        ],
    ]
    AreaConservation_energies = [3.69707, 57.13009, 454.492529]
    Volume_forces = [
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [
            [4.93960528, 0, -3.49282839],
            [-4.93960528, 0, -3.49282839],
            [0, 4.93960528, 3.49282839],
            [0, -4.93960528, 3.49282839],
        ],
        [
            [-107.5893328, 0, 76.0771468],
            [107.5893328, 0, 76.0771468],
            [0, -107.5893328, -76.0771468],
            [0, 107.5893328, -76.0771468],
        ],
    ]
    Volume_energies = [0, 19.92608051621174, 47.2656702899458]

    harmonic_args_and_vals = []
    FENE_args_and_vals = []
    Tether_args_and_vals = []
    BendingRigidity_args_and_vals = []
    Helfrich_args_and_vals = []
    AreaConservation_args_and_vals = []
    TriangleAreaConservation_args_and_vals = []
    Volume_args_and_vals = []

    for i in range(3):
        harmonic_args_and_vals.append(
            (*_harmonic_arg_list[i], harmonic_forces[i], harmonic_energies[i])
        )
        FENE_args_and_vals.append(
            (*_FENE_arg_list[i], FENE_forces[i], FENE_energies[i])
        )
        Tether_args_and_vals.append(
            (*_Tether_arg_list[i], Tether_forces[i], Tether_energies[i])
        )
        BendingRigidity_args_and_vals.append(
            (
                *_BendingRigidity_arg_list[i],
                BendingRigidity_forces[i],
                BendingRigidity_energies[i],
            )
        )
        AreaConservation_args_and_vals.append(
            (
                *_AreaConservation_arg_list[i],
                AreaConservation_forces[i],
                AreaConservation_energies[i],
            )
        )
        TriangleAreaConservation_args_and_vals.append(
            (
                *_TriangleAreaConservation_arg_list[i],
                AreaConservation_forces[i],
                AreaConservation_energies[i],
            )
        )
        Volume_args_and_vals.append(
            (*_Volume_arg_list[i], Volume_forces[i], Volume_energies[i])
        )
    for i in range(len(_Helfrich_arg_list)):
        Helfrich_args_and_vals.append(
            (*_Helfrich_arg_list[i], Helfrich_forces[i], Helfrich_energies[i])
        )
    return (
        harmonic_args_and_vals
        + FENE_args_and_vals
        + Tether_args_and_vals
        + AreaConservation_args_and_vals
        + TriangleAreaConservation_args_and_vals
        + BendingRigidity_args_and_vals
        + Helfrich_args_and_vals
        + Volume_args_and_vals
    )


def _find_type_name(pair_potential):
    """Determines if particle or mesh type has to be used."""
    if issubclass(pair_potential, hoomd.md.mesh.bending.Helfrich):
        return "A"
    else:
        return "mesh"


@pytest.fixture(scope="session")
def tetrahedron_snapshot_factory(device):
    def make_snapshot(d=1.0, particle_types=["A"], L=20):
        s = hoomd.Snapshot(device.communicator)
        N = 4
        if s.communicator.rank == 0:
            box = [L, L, L, 0, 0, 0]
            s.configuration.box = box
            s.particles.N = N

            base_positions = np.array(
                [
                    [1.0, 0.0, -1.0 / np.sqrt(2.0)],
                    [-1.0, 0.0, -1.0 / np.sqrt(2.0)],
                    [0.0, 1.0, 1.0 / np.sqrt(2.0)],
                    [0.0, -1.0, 1.0 / np.sqrt(2.0)],
                ]
            )
            # move particles slightly in direction of MPI decomposition which
            # varies by simulation dimension
            s.particles.position[:] = 0.5 * d * base_positions
            s.particles.types = particle_types
        return s

    return make_snapshot


@pytest.mark.parametrize(
    "mesh_potential_cls, potential_kwargs", get_mesh_potential_and_args()
)
def test_before_attaching(mesh_potential_cls, potential_kwargs):
    type_name = _find_type_name(mesh_potential_cls)

    mesh = hoomd.mesh.Mesh()
    mesh_potential = mesh_potential_cls(mesh)
    mesh_potential.params[type_name] = potential_kwargs

    assert mesh is mesh_potential.mesh
    for key in potential_kwargs:
        assert mesh_potential.params[type_name][key] == pytest.approx(
            potential_kwargs[key], rel=1e-6
        )

    mesh1 = hoomd.mesh.Mesh()
    mesh_potential.mesh = mesh1
    assert mesh1 is mesh_potential.mesh


@pytest.mark.parametrize(
    "mesh_potential_cls, potential_kwargs", get_mesh_potential_and_args()
)
def test_after_attaching(
    tetrahedron_snapshot_factory,
    simulation_factory,
    mesh_potential_cls,
    potential_kwargs,
):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    type_ids = [0, 0, 0, 0]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    type_name = _find_type_name(mesh_potential_cls)

    mesh_potential = mesh_potential_cls(mesh)
    mesh_potential.params[type_name] = potential_kwargs

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )

    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    sim.run(0)
    for key in potential_kwargs:
        assert mesh_potential.params[type_name][key] == pytest.approx(
            potential_kwargs[key], rel=1e-6
        )

    mesh1 = hoomd.mesh.Mesh()
    with pytest.raises(RuntimeError):
        mesh_potential.mesh = mesh1


@pytest.mark.parametrize(
    "mesh_potential_cls, potential_kwargs", get_mesh_potential_and_args()
)
def test_multiple_types(
    tetrahedron_snapshot_factory,
    simulation_factory,
    mesh_potential_cls,
    potential_kwargs,
):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5, particle_types=["A", "B"])
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh", "patch"]
    type_ids = [0, 0, 0, 1]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    mesh_potential = mesh_potential_cls(mesh)
    mesh_potential.params.default = potential_kwargs

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    sim.run(0)

    type_name = ["mesh", "patch"]

    if issubclass(mesh_potential_cls, hoomd.md.mesh.bending.Helfrich):
        type_name = ["A", "B"]

    for tn in type_name:
        for key in potential_kwargs:
            assert mesh_potential.params[tn][key] == pytest.approx(
                potential_kwargs[key], rel=1e-6
            )


def test_area(simulation_factory, tetrahedron_snapshot_factory):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh", "patch"]
    type_ids = [0, 0, 1, 0]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    mesh_potential = hoomd.md.mesh.conservation.Area(mesh)
    mesh_potential.params.default = dict(k=1, A0=1)

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    sim.run(0)

    np.testing.assert_allclose(
        mesh_potential.area,
        np.array([1.62633 * 3 / 4, 1.62633 / 4]),
        rtol=1e-2,
        atol=1e-5,
    )


def test_area_ignore_type(simulation_factory, tetrahedron_snapshot_factory):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh", "patch"]
    type_ids = [1, 0, 0, 0]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    mesh_potential = hoomd.md.mesh.conservation.Area(mesh, True)
    mesh_potential.params.default = dict(k=1, A0=1)

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    sim.run(0)

    print(mesh_potential.area)

    np.testing.assert_allclose(
        mesh_potential.area, np.array([1.62633]), rtol=1e-2, atol=1e-5
    )


def test_triangle_area(simulation_factory, tetrahedron_snapshot_factory):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    type_ids = [0, 0, 0, 0]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    mesh_potential = hoomd.md.mesh.conservation.TriangleArea(mesh)
    mesh_potential.params["mesh"] = dict(k=1, A0=1)

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    sim.run(0)

    np.testing.assert_allclose(mesh_potential.area, [1.62633], rtol=1e-2, atol=1e-5)


@pytest.mark.parametrize(
    "mesh_potential_cls, potential_kwargs, force, energy",
    get_mesh_potential_args_forces_and_energies(),
)
def test_forces_and_energies(
    tetrahedron_snapshot_factory,
    simulation_factory,
    mesh_potential_cls,
    potential_kwargs,
    force,
    energy,
):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh", "patch"]
    type_ids = [1, 1, 1, 1]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    mesh_potential = mesh_potential_cls(mesh)

    if issubclass(mesh_potential_cls, hoomd.md.mesh.bending.Helfrich):
        mesh_potential.params["A"] = potential_kwargs
    else:
        mesh_potential.params["mesh"] = potential_kwargs
        mesh_potential.params["patch"] = potential_kwargs

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator
    sim.run(0)
    sim_energies = sim.operations.integrator.forces[0].energies
    sim_forces = sim.operations.integrator.forces[0].forces
    if sim.device.communicator.rank == 0:
        assert sum(sim_energies) == pytest.approx(energy, rel=1e-2, abs=1e-5)
        np.testing.assert_allclose(sim_forces, force, rtol=1e-2, atol=1e-5)


def test_volume(simulation_factory, tetrahedron_snapshot_factory):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh", "patch"]
    type_ids = [0, 0, 1, 0]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    mesh_potential = hoomd.md.mesh.conservation.Volume(mesh)
    mesh_potential.params.default = dict(k=1, V0=1)

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    sim.run(0)

    np.testing.assert_allclose(
        mesh_potential.volume, [0.08042, 0.026807], rtol=1e-2, atol=1e-5
    )


def test_volume_ignore_type(simulation_factory, tetrahedron_snapshot_factory):
    snap = tetrahedron_snapshot_factory(d=0.969, L=5)
    sim = simulation_factory(snap)

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh", "patch"]
    type_ids = [0, 0, 1, 0]
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=type_ids, triangles=triangles)

    mesh_potential = hoomd.md.mesh.conservation.Volume(mesh, ignore_type=True)
    mesh_potential.params.default = dict(k=1, V0=1)

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    sim.run(0)

    np.testing.assert_allclose(mesh_potential.volume, [0.107227], rtol=1e-2, atol=1e-5)


@pytest.mark.parametrize(
    "mesh_potential_cls, potential_kwargs",
    [
        (hoomd.md.mesh.conservation.Volume, dict(k=1, V0=1)),
        (hoomd.md.mesh.bending.Helfrich, dict(k=1)),
    ],
)
@pytest.mark.parametrize("attach_before_edit", [False, True])
def test_unoriented_mesh_error(
    simulation_factory,
    tetrahedron_snapshot_factory,
    mesh_potential_cls,
    potential_kwargs,
    attach_before_edit,
):
    sim = simulation_factory(tetrahedron_snapshot_factory(d=0.969, L=5))
    mesh = hoomd.mesh.Mesh()
    triangles = [[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    mesh.triangulation = dict(type_ids=[0, 0, 0, 0], triangles=triangles)

    mesh_potential = mesh_potential_cls(mesh)
    mesh_potential.params.default = potential_kwargs

    integrator = hoomd.md.Integrator(dt=0.005)

    integrator.forces.append(mesh_potential)

    langevin = hoomd.md.methods.Langevin(
        kT=1, filter=hoomd.filter.All(), default_gamma=0.1
    )
    integrator.methods.append(langevin)
    sim.operations.integrator = integrator

    if attach_before_edit:
        sim.run(0)

    triangles[0] = [2, 0, 1]
    with pytest.warns(UserWarning, match="not consistently oriented"):
        mesh.triangulation = dict(type_ids=[0, 0, 0, 0], triangles=triangles)

    with pytest.raises(RuntimeError, match="requires a consistently oriented mesh"):
        sim.run(0)


def test_auto_detach_simulation(simulation_factory, tetrahedron_snapshot_factory):
    sim = simulation_factory(tetrahedron_snapshot_factory(d=0.969, L=5))
    mesh = hoomd.mesh.Mesh()
    mesh.triangulation = dict(type_ids=[0, 0], triangles=[[0, 1, 2], [0, 2, 3]])

    harmonic = hoomd.md.mesh.bond.Harmonic(mesh)
    harmonic.params["mesh"] = dict(k=1, r0=1)

    harmonic_2 = hoomd.md.mesh.bond.Harmonic(mesh)
    harmonic_2.params["mesh"] = dict(k=5, r0=1.1)

    integrator = hoomd.md.Integrator(dt=0.005, forces=[harmonic, harmonic_2])

    integrator.methods.append(
        hoomd.md.methods.Langevin(kT=1, filter=hoomd.filter.All())
    )
    sim.operations.integrator = integrator

    sim.run(0)
    del integrator.forces[1]
    assert mesh._attached
    assert hasattr(mesh, "_cpp_obj")
    del integrator.forces[0]
    assert not mesh._attached
    assert mesh._cpp_obj is None


def test_helfrich_curvatures(simulation_factory, tetrahedron_snapshot_factory):
    sim = simulation_factory(tetrahedron_snapshot_factory(d=0.969, L=5))
    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(
        type_ids=[0, 0, 0, 0], triangles=[[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    )

    helfrich = hoomd.md.mesh.bending.Helfrich(mesh)
    helfrich.params["A"] = dict(k=1.0, H0=0.0)

    integrator = hoomd.md.Integrator(dt=0.005, forces=[helfrich])
    integrator.methods.append(
        hoomd.md.methods.Langevin(kT=1, filter=hoomd.filter.All())
    )
    sim.operations.integrator = integrator
    sim.run(0)

    mean_curvature = 4 / (0.969 * np.sqrt(6))
    curvatures = helfrich.curvatures

    # curvatures are gathered on the root rank, other ranks get None
    if sim.device.communicator.rank == 0:
        assert len(curvatures) == 4
        np.testing.assert_allclose(curvatures, mean_curvature, rtol=1e-5)
    else:
        assert curvatures is None


@pytest.mark.parametrize("H0", [0.0, 0.5])
def test_helfrich_curvatures_with_non_mesh_particles(device, simulation_factory, H0):
    d = 0.969

    mesh_tags = [0, 2, 3, 5]
    non_mesh_tags = [1, 4, 6]

    snap = hoomd.Snapshot(device.communicator)
    if snap.communicator.rank == 0:
        snap.configuration.box = [5, 5, 5, 0, 0, 0]
        snap.particles.N = 7
        snap.particles.types = ["A", "B"]

        tetrahedron = (
            0.5
            * d
            * np.array(
                [
                    [1.0, 0.0, -1.0 / np.sqrt(2.0)],
                    [-1.0, 0.0, -1.0 / np.sqrt(2.0)],
                    [0.0, 1.0, 1.0 / np.sqrt(2.0)],
                    [0.0, -1.0, 1.0 / np.sqrt(2.0)],
                ]
            )
        )
        others = np.array([[1.5, 1.5, 1.5], [-1.5, -1.5, 1.5], [1.5, -1.5, -1.5]])
        snap.particles.position[mesh_tags] = tetrahedron
        snap.particles.position[non_mesh_tags] = others
        snap.particles.typeid[mesh_tags] = 0
        snap.particles.typeid[non_mesh_tags] = 1

    sim = simulation_factory(snap)

    triangles = [[3, 2, 0], [0, 2, 5], [3, 0, 5], [2, 3, 5]]
    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(type_ids=[0, 0, 0, 0], triangles=triangles)

    helfrich = hoomd.md.mesh.bending.Helfrich(mesh)
    helfrich.params["A"] = dict(k=1.0, H0=H0)
    helfrich.params["B"] = dict(k=1.0, H0=H0)

    integrator = hoomd.md.Integrator(dt=0.005, forces=[helfrich])
    integrator.methods.append(
        hoomd.md.methods.Langevin(kT=1, filter=hoomd.filter.All())
    )
    sim.operations.integrator = integrator
    sim.run(0)

    curvatures = helfrich.curvatures

    if sim.device.communicator.rank == 0:
        expected = np.zeros(7)
        expected[mesh_tags] = 4 / (d * np.sqrt(6))
        assert len(curvatures) == 7
        np.testing.assert_allclose(curvatures, expected, rtol=1e-5, atol=1e-12)
    else:
        assert curvatures is None


def test_helfrich_virials_with_non_mesh_particles(device, simulation_factory):
    d = 0.969

    mesh_tags = [0, 2, 3, 5]
    non_mesh_tags = [1, 4, 6]

    snap = hoomd.Snapshot(device.communicator)
    if snap.communicator.rank == 0:
        snap.configuration.box = [5, 5, 5, 0, 0, 0]
        snap.particles.N = 7
        snap.particles.types = ["A", "B"]

        # deformed tetrahedron to give non-zero forces and virials
        tetrahedron = (
            0.5
            * d
            * np.array(
                [
                    [1.3, 0.0, -0.8 / np.sqrt(2.0)],
                    [-1.3, 0.0, -0.8 / np.sqrt(2.0)],
                    [0.0, 1.0, 0.8 / np.sqrt(2.0)],
                    [0.0, -1.0, 0.8 / np.sqrt(2.0)],
                ]
            )
        )
        others = np.array([[1.5, 1.5, 1.5], [-1.5, -1.5, 1.5], [1.5, -1.5, -1.5]])
        snap.particles.position[mesh_tags] = tetrahedron
        snap.particles.position[non_mesh_tags] = others
        snap.particles.typeid[mesh_tags] = 0
        snap.particles.typeid[non_mesh_tags] = 1

    sim = simulation_factory(snap)
    sim.always_compute_pressure = True

    triangles = [[3, 2, 0], [0, 2, 5], [3, 0, 5], [2, 3, 5]]
    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(type_ids=[0, 0, 0, 0], triangles=triangles)

    helfrich = hoomd.md.mesh.bending.Helfrich(mesh)
    helfrich.params["A"] = dict(k=10.0, H0=0.0)
    helfrich.params["B"] = dict(k=10.0, H0=0.0)

    integrator = hoomd.md.Integrator(dt=0.005, forces=[helfrich])
    integrator.methods.append(
        hoomd.md.methods.ConstantVolume(filter=hoomd.filter.All())
    )
    sim.operations.integrator = integrator

    for _ in range(3):
        sim.run(1)
        virials = helfrich.virials

        if sim.device.communicator.rank == 0:
            assert np.any(virials[mesh_tags] != 0)
            np.testing.assert_array_equal(virials[non_mesh_tags], 0)


@pytest.mark.parametrize("reverse", [False, True])
def test_helfrich_curvature_sign(
    simulation_factory, tetrahedron_snapshot_factory, reverse
):
    d = 0.969
    snap = tetrahedron_snapshot_factory(d=d, L=5)
    sim = simulation_factory(snap)

    positions = (
        0.5
        * d
        * np.array(
            [
                [1.0, 0.0, -1.0 / np.sqrt(2.0)],
                [-1.0, 0.0, -1.0 / np.sqrt(2.0)],
                [0.0, 1.0, 1.0 / np.sqrt(2.0)],
                [0.0, -1.0, 1.0 / np.sqrt(2.0)],
            ]
        )
    )

    mesh = hoomd.mesh.Mesh()
    mesh.types = ["mesh"]
    mesh.triangulation = dict(
        type_ids=[0, 0, 0, 0], triangles=[[2, 1, 0], [0, 1, 3], [2, 0, 3], [1, 2, 3]]
    )
    mesh.orient(positions=positions, reverse=reverse)

    helfrich = hoomd.md.mesh.bending.Helfrich(mesh)
    helfrich.params["A"] = dict(k=1.0, H0=0.0)
    volume = hoomd.md.mesh.conservation.Volume(mesh)
    volume.params["mesh"] = dict(k=0.0, V0=1.0)

    integrator = hoomd.md.Integrator(dt=0.005, forces=[helfrich, volume])
    sim.operations.integrator = integrator
    sim.run(0)

    curvatures = helfrich.curvatures

    # A positive volume orientation gives a positive curvature on a convex mesh.
    expected_sign = -1 if reverse else 1
    assert np.sign(volume.volume[0]) == expected_sign
    if sim.device.communicator.rank == 0:
        np.testing.assert_allclose(
            curvatures, expected_sign * 4 / (d * np.sqrt(6)), rtol=1e-5
        )
