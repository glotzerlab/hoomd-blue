# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

import numpy as np
import pytest

import hoomd
import hoomd.conftest
from hoomd import md


def test_type_shapes(simulation_factory, two_particle_snapshot_factory):
    alj = md.pair.aniso.ALJ(md.nlist.Cell(buffer=0.1))
    sim = simulation_factory(two_particle_snapshot_factory(d=2.0))
    sim.operations.integrator = md.Integrator(0.005, forces=[alj])

    alj.r_cut.default = 2.5
    octahedron = [
        (0.5, 0, 0),
        (-0.5, 0, 0),
        (0, 0.5, 0),
        (0, -0.5, 0),
        (0, 0, 0.5),
        (0, 0, -0.5),
    ]
    faces = [
        [5, 3, 1],
        [0, 3, 5],
        [1, 3, 4],
        [4, 3, 0],
        [5, 2, 0],
        [1, 2, 5],
        [0, 2, 4],
        [4, 2, 1],
    ]
    rounding_radius = 0.1
    alj.shape["A"] = {
        "vertices": octahedron,
        "faces": faces,
        "rounding_radii": rounding_radius,
    }
    # We use a non-zero sigma_i to ensure that it is added appropriately to the
    # rounding radius.
    alj.params[("A", "A")] = {
        "epsilon": 1.0,
        "sigma_i": 0.1,
        "sigma_j": 0.1,
        "alpha": 1,
    }
    with pytest.raises(hoomd.error.DataAccessError):
        alj.type_shapes

    def get_rounding_radius(base, param_spec):
        modification = param_spec["sigma_i"] * param_spec["contact_ratio_i"]
        return rounding_radius + modification / 2

    sim.run(0)
    shape_spec = alj.type_shapes
    assert len(shape_spec) == 1
    shape_spec = shape_spec[0]
    assert shape_spec["type"] == "ConvexPolyhedron"
    assert np.allclose(shape_spec["vertices"], octahedron)
    assert np.isclose(
        shape_spec["rounding_radius"],
        get_rounding_radius(rounding_radius, alj.params[("A", "A")]),
    )

    ellipse_axes = (0.1, 0.2, 0.3)
    alj.shape["A"] = {"vertices": [], "faces": [], "rounding_radii": ellipse_axes}
    shape_spec = alj.type_shapes
    assert len(shape_spec) == 1
    shape_spec = shape_spec[0]
    assert shape_spec["type"] == "Ellipsoid"
    assert np.isclose(
        shape_spec["a"], get_rounding_radius(ellipse_axes[0], alj.params[("A", "A")])
    )
    assert np.isclose(
        shape_spec["a"], get_rounding_radius(ellipse_axes[1], alj.params[("A", "A")])
    )
    assert np.isclose(
        shape_spec["a"], get_rounding_radius(ellipse_axes[2], alj.params[("A", "A")])
    )

    sim.operations.integrator.forces.remove(alj)

    sim = simulation_factory(two_particle_snapshot_factory(dimensions=2, d=2))
    sim.operations.integrator = md.Integrator(0.005, forces=[alj])
    square = [(0.5, 0, 0), (-0.5, 0, 0), (-0.5, -0.5, 0), (0.5, 0.5, 0)]
    alj.shape["A"] = {
        "vertices": square,
        "faces": [],
        "rounding_radii": rounding_radius,
    }

    sim.run(0)
    shape_spec = alj.type_shapes
    assert len(shape_spec) == 1
    shape_spec = shape_spec[0]
    assert shape_spec["type"] == "Polygon"
    assert np.allclose(shape_spec["vertices"], np.array(square)[:, :2])
    assert np.isclose(
        shape_spec["rounding_radius"],
        get_rounding_radius(rounding_radius, alj.params[("A", "A")]),
    )

    alj.shape["A"] = {"vertices": [], "faces": [], "rounding_radii": ellipse_axes}
    shape_spec = alj.type_shapes
    assert len(shape_spec) == 1
    shape_spec = shape_spec[0]
    assert shape_spec["type"] == "Ellipsoid"
    assert np.isclose(
        shape_spec["a"], get_rounding_radius(ellipse_axes[0], alj.params[("A", "A")])
    )
    assert np.isclose(
        shape_spec["a"], get_rounding_radius(ellipse_axes[1], alj.params[("A", "A")])
    )


def _wca(x, sigma, epsilon=1.0):
    """Analytic result for WCA, used to compare against logged energies."""
    if x >= 2 ** (1 / 6) * sigma:
        return 0.0
    return 4 * epsilon * ((sigma / x) ** 12 - (sigma / x) ** 6) + epsilon


def _two_body_alj(simulation_factory, two_particle_snapshot_factory, r, shape, params):
    alj = md.pair.aniso.ALJ(md.nlist.Cell(buffer=0.1), default_r_cut=4.0)
    alj.shape["A"] = shape
    alj.params[("A", "A")] = {"epsilon": 1.0, **params}
    sim = simulation_factory(two_particle_snapshot_factory(d=r))
    sim.operations.integrator = md.Integrator(0.005, forces=[alj])
    sim.run(0)
    return sim, alj


# With sigma = 1.5, M_ij = 2 * (R - sigma / 2) is -0.5 at every separation and orientation.
SPHERE_RADIUS = 0.5
SPHERE = {"vertices": [], "faces": [], "rounding_radii": SPHERE_RADIUS}
SPHERE_PARAMS = {
    "sigma_i": 1.5,
    "sigma_j": 1.5,
    "contact_ratio_i": 0.01,
    "contact_ratio_j": 0.01,
}


def test_central_wca_energy_octahedron_tips(
    simulation_factory, two_particle_snapshot_factory
):
    """The repulsive central term is a WCA potential in d = r - M_ij."""
    octahedron = [
        (0.5, 0, 0),
        (-0.5, 0, 0),
        (0, 0.5, 0),
        (0, -0.5, 0),
        (0, 0, 0.5),
        (0, 0, -0.5),
    ]
    faces = [
        [5, 3, 1],
        [0, 3, 5],
        [1, 3, 4],
        [4, 3, 0],
        [5, 2, 0],
        [1, 2, 5],
        [0, 2, 4],
        [4, 2, 1],
    ]
    vertex_distance = 0.5
    insphere_diameter = 1 / np.sqrt(3)
    gap = 0.03
    r = 2 * vertex_distance + gap
    _, alj = _two_body_alj(
        simulation_factory,
        two_particle_snapshot_factory,
        r,
        {"vertices": octahedron, "faces": faces},
        {
            "sigma_i": insphere_diameter,
            "sigma_j": insphere_diameter,
            "alpha": 0,
            "contact_ratio_i": 0.01,
            "contact_ratio_j": 0.01,
        },
    )

    d = r - 2 * (vertex_distance - insphere_diameter / 2)
    assert _wca(d, insphere_diameter) > 0
    np.testing.assert_allclose(alj.energy, _wca(d, insphere_diameter), rtol=1e-6)


def test_central_wca_force_is_energy_derivative(
    simulation_factory, two_particle_snapshot_factory
):
    """The repulsive central force is -dU/dr."""
    r = 1.1
    h = 1e-6
    sim, alj = _two_body_alj(
        simulation_factory,
        two_particle_snapshot_factory,
        r,
        SPHERE,
        {**SPHERE_PARAMS, "alpha": 0},
    )
    force = alj.forces
    energies = []
    for r_eval in (r + h, r - h):
        # Move the particles to separation r_eval along x and recompute.
        snapshot = sim.state.get_snapshot()
        if snapshot.communicator.rank == 0:
            snapshot.particles.position[:, 0] = [-r_eval / 2, r_eval / 2]
        sim.state.set_snapshot(snapshot)
        sim.run(0)
        energies.append(alj.energy)

    if sim.device.communicator.rank == 0:
        assert energies[0] != energies[1]
        numerical_force = -(energies[0] - energies[1]) / (2 * h)
        np.testing.assert_allclose(force[1][0], numerical_force, rtol=1e-5)
        np.testing.assert_allclose(force[0][0], -numerical_force, rtol=1e-5)


def test_central_wca_zero_past_cutoff(
    simulation_factory, two_particle_snapshot_factory
):
    """The repulsive central term vanishes for d >= 2^(1/6) sigma."""
    sim, alj = _two_body_alj(
        simulation_factory,
        two_particle_snapshot_factory,
        1.25,
        SPHERE,
        {**SPHERE_PARAMS, "alpha": 0},
    )
    assert alj.energy == 0
    if sim.device.communicator.rank == 0:
        np.testing.assert_array_equal(alj.forces, 0)


def test_central_alpha_parity(simulation_factory, two_particle_snapshot_factory):
    """Inside the WCA range the full and repulsive central terms differ by epsilon."""
    r = 1.1
    results = {}
    for alpha in (0, 1):
        sim, alj = _two_body_alj(
            simulation_factory,
            two_particle_snapshot_factory,
            r,
            SPHERE,
            {**SPHERE_PARAMS, "alpha": alpha},
        )
        results[alpha] = (alj.energy, alj.forces)

    np.testing.assert_allclose(results[0][0] - results[1][0], 1.0, rtol=1e-6)
    if sim.device.communicator.rank == 0:
        np.testing.assert_allclose(results[0][1], results[1][1], rtol=1e-6)


@pytest.mark.parametrize("alpha", [0, 1])
def test_central_off(simulation_factory, two_particle_snapshot_factory, alpha):
    """With central=False only the contact term contributes."""
    contact_ratio = 0.15
    gap = 0.1
    r = 2 * SPHERE_RADIUS + gap
    _, alj = _two_body_alj(
        simulation_factory,
        two_particle_snapshot_factory,
        r,
        SPHERE,
        {
            **SPHERE_PARAMS,
            "alpha": alpha,
            "contact_ratio_i": contact_ratio,
            "contact_ratio_j": contact_ratio,
            "central": False,
        },
    )

    contact_sigma = contact_ratio * SPHERE_PARAMS["sigma_i"]
    assert _wca(gap, contact_sigma) > 0
    np.testing.assert_allclose(alj.energy, _wca(gap, contact_sigma), rtol=1e-6)


def test_default_shape_still_allows_setting():
    """Ensure setting the default shape for an ALJ still allows the shape to be
    set for specific types."""
    alj = hoomd.md.pair.aniso.ALJ(hoomd.md.nlist.Cell(2))

    vertices = [
        [0.0, 0.0, 1.24902477],
        [-0.58879592, -1.01982445, -0.41634159],
        [-0.58879592, 1.01982445, -0.41634159],
        [1.17759184, 0.0, -0.41634159],
    ]

    faces = [[1, 2, 3], [0, 1, 3], [0, 2, 1], [0, 3, 2]]

    alj.shape.default = dict(vertices=[], faces=[])

    alj.shape["A"] = dict(vertices=vertices, faces=faces)
