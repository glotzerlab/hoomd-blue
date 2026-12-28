# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

"""MD updaters.

.. invisible-code-block: python

    simulation = hoomd.util.make_example_simulation()

"""

from hoomd.md import _md
import hoomd
from hoomd.error import (
    SimulationDefinitionError,
    MPINotAvailableError,
    TypeConversionError,
)
from hoomd.operation import Updater
from hoomd.data import syncedlist
from hoomd.data.parameterdicts import ParameterDict
from hoomd.data.typeconverter import OnlyTypes, positive_int, positive_real
from hoomd.logging import log
from hoomd.mesh import Mesh
from hoomd.md.mesh.potential import MeshPotential
import inspect
import math
import warnings


class ZeroMomentum(Updater):
    r"""Zeroes system momentum.

    Args:
        trigger (hoomd.trigger.trigger_like): Select the timesteps to zero
            momentum.

    `ZeroMomentum` computes the center of mass linear momentum of the system:

    .. math::

        \vec{p} = \frac{1}{N_\mathrm{free,central}}
                  \sum_{i \in \mathrm{free,central}}
                  m_i \vec{v}_i

    and removes it:

    .. math::

        \vec{v}_i' = \vec{v}_i - \frac{\vec{p}}{m_i}

    where the index :math:`i` includes only free and central particles (and
    excludes consitutent particles of rigid bodies).

    Note:
        `ZeroMomentum` executes on the CPU even when using a GPU device.

    .. rubric:: Example:

    .. code-block:: python

            zero_momentum = hoomd.md.update.ZeroMomentum(
                hoomd.trigger.Periodic(100)
            )
    """

    __doc__ = (
        inspect.cleandoc(__doc__) + "\n\n" + inspect.cleandoc(Updater._doc_inherited)
    )

    def __init__(self, trigger):
        # initialize base class
        super().__init__(trigger)

    def _attach_hook(self):
        # create the c++ mirror class
        self._cpp_obj = _md.ZeroMomentumUpdater(
            self._simulation.state._cpp_sys_def, self.trigger
        )


class ReverseNonequilibriumShearFlow(Updater):
    r"""Reverse nonequilibrium shear flow.

    Args:
        filter (hoomd.filter.filter_like): Subset of particles on which to
            apply this updater.

        trigger (hoomd.trigger.trigger_like): Select the time steps on which to
            swap momentum.

        num_swaps (int): Maximum number of pairs to swap per update.

        slab_width (float): Width of momentum-exchange slabs.

        target_momentum (float): Target magnitude of momentum for swapped
            particles (must be positive).

    `ReverseNonequilibriumShearFlow` generates a bidirectional shear flow in
    *x* by imposing a momentum flux on MD particles in *y*. Particles are
    selected from two momentum-exchange slabs with normal to *y*, width *w*,
    and separated by :math:`L_y/2`. The lower slab accordingly has particles
    with :math:`-L_y/2 \le y < -L_y/2 + w`, while the upper slab has particles
    with :math:`0 \le y < w`.

    MD particles are sorted into these slabs, and the particles whose *x*
    momenta are closest to the `target_momentum` :math:`p_0` in the lower slab
    and :math:`-p_0` in the upper slab are selected for a momentum swap.
    Up to `num_swaps` swaps are executed each time.

    The amount of momentum transferred from the lower slab to the upper slab
    is accumulated into `summed_exchanged_momentum`. This quantity can be used
    to calculate the momentum flux and, in conjunction with the shear velocity
    field that is generated, determine the shear viscosity.

    Note:
        Rigid body constituent particles should not be included in ``filter``.

    .. rubric:: Examples:

    To implement the method as originally proposed by `Müller-Plathe`_,
    only the fastest particle and the slowest particle in the momentum-exchange
    slabs are swapped. Set `num_swaps` to 1 and `target_momentum` at its
    default value of infinity.

    .. code-block:: python

            flow = hoomd.md.update.ReverseNonequilibriumShearFlow(
                trigger=1, filter=hoomd.filter.All(), num_swaps=1, slab_width=1
            )
            simulation.operations.updaters.append(flow)

    An alternative approach proposed by `Tenney and Maginn`_ swaps particles
    that are instead closest to the `target_momentum`, typically requiring more
    swaps per update.

    .. code-block:: python

            flow = hoomd.md.update.ReverseNonequilibriumShearFlow(
                trigger=1,
                filter=hoomd.filter.All(),
                num_swaps=10,
                slab_width=1,
                target_momentum=5,
            )
            simulation.operations.updaters.append(flow)

    {inherited}

    **Members defined in** `ReverseNonequilibriumShearFlow`:

    Attributes:
        num_swaps (int): Maximum number of times to swap momentum per update.

            .. rubric:: Example:

            .. code-block:: python

                flow.num_swaps = 10

        slab_width (float): Width of momentum-exchange slabs.

            .. rubric:: Example:

            .. code-block:: python

                flow.slab_width = 1

        target_momentum (float): Target momentum for swapped particles.

            .. rubric:: Example:

            .. code-block:: python

                flow.target_momentum = 5

    .. _Müller-Plathe: https://doi.org/10.1103/PhysRevE.59.4894
    .. _Tenney and Maginn: https://doi.org/10.1063/1.3276454

    """

    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Updater._doc_inherited)
    )

    def __init__(
        self, trigger, filter, num_swaps, slab_width, target_momentum=math.inf
    ):
        super().__init__(trigger)

        param_dict = ParameterDict(
            filter=hoomd.filter.ParticleFilter,
            num_swaps=int(num_swaps),
            slab_width=float(slab_width),
            target_momentum=OnlyTypes(float, preprocess=positive_real),
        )
        param_dict["filter"] = filter
        param_dict["target_momentum"] = target_momentum
        self._param_dict.update(param_dict)

    def _attach_hook(self):
        group = self._simulation.state._get_group(self.filter)
        if isinstance(self._simulation.device, hoomd.device.GPU):
            class_ = _md.ReverseNonequilibriumShearFlowGPU
        else:
            class_ = _md.ReverseNonequilibriumShearFlow

        self._cpp_obj = class_(
            self._simulation.state._cpp_sys_def,
            self.trigger,
            self.num_swaps,
            self.slab_width,
            self.target_momentum,
            group,
        )

        super()._attach_hook()

    @log(category="scalar", requires_run=True)
    def summed_exchanged_momentum(self):
        r"""float: Total momentum exchanged.

        This quantity is the total momentum exchanged from the lower slab
        to the upper slab.

        """
        return self._cpp_obj.summed_exchanged_momentum


class ReversePerturbationFlow(Updater):
    """Reverse Perturbation method to establish shear flow.

    Args:
        filter (hoomd.filter.filter_like): Subset of particles on which to
            apply this updater.

        flow_target (hoomd.variant.variant_like): Target value of the
            time-integrated momentum flux.
            :math:`[\\delta t \\cdot \\mathrm{mass} \\cdot \\mathrm{length}
            \\cdot \\mathrm{time}^{-1}]` - where :math:`\\delta t` is the
            integrator step size.

        slab_direction (str): Direction perpendicular to the slabs. Can be "x",
            "y", or "z"

        flow_direction (str): Direction of the flow. Can be "x",
            "y", or "z"

        n_slabs (int): Number of slabs used to divide the simulation box along
            the shear gradient. Using too few slabs will lead to a larger volume
            being disturbed by the momentum exchange, while using too many slabs
            may mean that there are not enough particles to exchange the target
            momentum.

        max_slab (int): Id < n_slabs where the max velocity component is search
            for. If set < 0 the value is set to its default n_slabs/2.

        min_slab (int): Id < n_slabs where the min velocity component is search
            for. If set < 0 the value is set to its default 0.

    "Florian Mueller-Plathe. Reversing the perturbation in nonequilibrium
    molecular dynamics: An easy way to calculate the shear viscosity of fluids.
    Phys. Rev. E, 59:4894-4898, May 1999."

    The simulation box is divided in a number of slabs.  Two distinct slabs of
    those are chosen. The "max" slab searches for the maximum velocity component
    in flow direction while the "min" slab searches for the minimum velocity
    component. Afterward, both velocity components are swapped.

    This introduces a momentum flow, which drives the flow. The strength of this
    flow is set through the `flow_target` argument, which defines a target value
    for the time-integrated momentum flux. The searching and swapping is
    repeated until the target is reached. Depending on the target sign, the
    "max" and "min" slab might be swapped.

    Attention:
        * This updater uses ``hoomd.trigger.Periodic(1)`` as a trigger, meaning
          it is applied every timestep.
        * This updater works currently only with orthorhombic boxes.

    Note:
        The attributes of this updater are immutable once the updater is
        attached to a simulation.

    .. rubric:: Example:

    .. code-block:: python

            # const integrated flow with 0.1 slope for max 1e8 timesteps
            ramp = hoomd.variant.Ramp(0.0, 0.1e8, 0, int(1e8))
            # velocity gradient in z direction and shear flow in x direction.
            mpf = hoomd.md.update.ReversePerturbationFlow(
                filter=hoomd.filter.All(),
                flow_target=ramp,
                slab_direction="Z",
                flow_direction="X",
                n_slabs=20,
            )

    {inherited}

    **Members defined in** `ReversePerturbationFlow`:

    Attributes:
        filter (hoomd.filter.filter_like): Subset of particles on which to
            apply this updater.

        flow_target (hoomd.variant.Variant): Target value of the
            time-integrated momentum flux.

        slab_direction (str): Direction perpendicular to the
            slabs.

        flow_direction (str): Direction of the flow.

        n_slabs (int): Number of slabs.

        max_slab (int): Id < n_slabs where the max velocity component is
            searched for.

        min_slab (int): Id < n_slabs where the min velocity component is
            searched for.
    """

    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Updater._doc_inherited)
    )

    def __init__(
        self,
        filter,
        flow_target,
        slab_direction,
        flow_direction,
        n_slabs,
        max_slab=-1,
        min_slab=-1,
    ):
        warnings.warn(
            "ReversePerturbationFlow is deprecated, use ReverseNonequilibriumShearFlow",
            DeprecationWarning,
            stacklevel=2,
        )
        params = ParameterDict(
            filter=hoomd.filter.ParticleFilter,
            flow_target=hoomd.variant.Variant,
            slab_direction=OnlyTypes(str, strict=True, postprocess=self._to_lowercase),
            flow_direction=OnlyTypes(str, strict=True, postprocess=self._to_lowercase),
            n_slabs=OnlyTypes(int, preprocess=self._preprocess_n_slabs),
            max_slab=OnlyTypes(int, preprocess=self._preprocess_max_slab),
            min_slab=OnlyTypes(int, preprocess=self._preprocess_min_slab),
            flow_epsilon=float(1e-2),
        )
        params.update(
            dict(
                filter=filter,
                flow_target=flow_target,
                slab_direction=slab_direction,
                flow_direction=flow_direction,
                n_slabs=n_slabs,
            )
        )
        self._param_dict.update(params)
        self._param_dict.update(dict(max_slab=max_slab))
        self._param_dict.update(dict(min_slab=min_slab))

        # This updater has to be applied every timestep
        super().__init__(hoomd.trigger.Periodic(1))

    def _to_lowercase(self, letter):
        return letter.lower()

    def _preprocess_n_slabs(self, n_slabs):
        if n_slabs < 0:
            raise ValueError(
                f"The number of slabs is negative, \
                              n_slabs = {n_slabs}"
            )
        return n_slabs

    def _preprocess_max_slab(self, max_slab):
        if max_slab < 0:
            max_slab = self.n_slabs / 2
        if max_slab <= -1 or max_slab > self.n_slabs:
            raise ValueError(f"Invalid max_slab of {max_slab}")
        return max_slab

    def _preprocess_min_slab(self, min_slab):
        if min_slab < 0:
            min_slab = 0
        if min_slab <= -1 or min_slab > self.n_slabs:
            raise ValueError(f"Invalid min_slab of {min_slab}")
        if min_slab == self.max_slab:
            raise ValueError(
                f"Min and max slab are equal. \
                              min_slab = max_slab = {min_slab}"
            )
        return min_slab

    def _attach_hook(self):
        group = self._simulation.state._get_group(self.filter)
        sys_def = self._simulation.state._cpp_sys_def
        if isinstance(self._simulation.device, hoomd.device.CPU):
            self._cpp_obj = _md.MuellerPlatheFlow(
                sys_def,
                self.trigger,
                group,
                self.flow_target,
                self.slab_direction,
                self.flow_direction,
                self.n_slabs,
                self.min_slab,
                self.max_slab,
                self.flow_epsilon,
            )
        else:
            self._cpp_obj = _md.MuellerPlatheFlowGPU(
                sys_def,
                self.trigger,
                group,
                self.flow_target,
                self.slab_direction,
                self.flow_direction,
                self.n_slabs,
                self.min_slab,
                self.max_slab,
                self.flow_epsilon,
            )

    @log(category="scalar", requires_run=True)
    def summed_exchanged_momentum(self):
        """Returns the summed up exchanged velocity of the full simulation."""
        return self._cpp_obj.summed_exchanged_momentum


class ActiveRotationalDiffusion(Updater):
    r"""Updater to introduce rotational diffusion with an active force.

    Args:
        trigger (hoomd.trigger.trigger_like): Select the timesteps to update
            rotational diffusion.
        active_force (hoomd.md.force.Active): The active force associated with
            the updater can be any subclass of the class
            `hoomd.md.force.Active`.
        rotational_diffusion (hoomd.variant.variant_like): The rotational
            diffusion as a function of time.

    `ActiveRotationalDiffusion` works directly with `hoomd.md.force.Active` or
    `hoomd.md.force.ActiveOnManifold` to apply rotational diffusion to the
    particle quaternions :math:`\mathbf{q}_i` in simulations with active forces.
    The persistence length of an active particle's path is :math:`v_0 / D_r`.

    In 2D, the diffusion follows :math:`\delta \theta / \delta t = \Gamma
    \sqrt{2 D_r / \delta t}`, where :math:`D_r` is the rotational diffusion
    constant and the :math:`\Gamma` unit-variance random variable.

    In 3D, :math:`\hat{p}_i` is a unit vector in 3D space, and the diffusion
    follows :math:`\delta \hat{p}_i / \delta t = \Gamma \sqrt{2 D_r / \delta t}
    (\hat{p}_i (\cos \theta - 1) + \hat{p}_r \sin \theta)`, where
    :math:`\hat{p}_r` is an uncorrelated random unit vector.

    When used with `hoomd.md.force.ActiveOnManifold`, rotational diffusion is
    performed in the tangent plane of the manifold.

    Tip:
        Use `hoomd.md.force.Active.create_diffusion_updater` to construct
        a `ActiveRotationalDiffusion` instance.

    {inherited}


    **Members defined in** `ActiveRotationalDiffusion`:

    Attributes:
        active_force (hoomd.md.force.Active): The active force associated with
            the updater. This is not settable after construction.
        rotational_diffusion (hoomd.variant.Variant): The rotational diffusion
            as a function of time.
    """

    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Updater._doc_inherited)
    )

    def __init__(self, trigger, active_force, rotational_diffusion):
        super().__init__(trigger)
        param_dict = ParameterDict(
            rotational_diffusion=hoomd.variant.Variant,
            active_force=hoomd.md.force.Active,
        )
        param_dict["rotational_diffusion"] = rotational_diffusion
        param_dict["active_force"] = active_force
        self._add_dependency(active_force)
        self._param_dict.update(param_dict)

    def _attach_hook(self):
        # Since integrators are attached first, if the active force is not
        # attached then the active force is not a part of the simulation, and we
        # should error.
        if not self.active_force._attached:
            raise SimulationDefinitionError(
                "Active force for ActiveRotationalDiffusion object does not "
                "belong to the simulation integrator."
            )
        if self.active_force._simulation is not self._simulation:
            raise SimulationDefinitionError(
                "Active force for ActiveRotationalDiffusion object belongs to "
                "another simulation."
            )
        self._cpp_obj = _md.ActiveRotationalDiffusionUpdater(
            self._simulation.state._cpp_sys_def,
            self.trigger,
            self.rotational_diffusion,
            self.active_force._cpp_obj,
        )

    def _handle_removed_dependency(self, active_force):
        sim = self._simulation
        if sim is not None:
            sim._operations.updaters.remove(self)
        super()._handle_removed_dependency(active_force)

    def _setattr_param(self, attr, value):
        if attr == "active_force":
            raise ValueError("active_force is not settable after construction.")
        super()._setattr_param(attr, value)


def _selection_fraction(number):
    """Ensure that a value is in the interval (0, 1]."""
    number = positive_real(number)
    if number > 1:
        raise TypeConversionError("Expected a number in the interval (0, 1].")
    return number


class MeshDynamicalBonding(Updater):
    r"""Dynamical bonding of the applied mesh that allows edge flips according to
    a Metropolic Monte Carlo algorithm.

    Args:
        trigger (hoomd.trigger.trigger_like): Select the timesteps to triger bond
            flip attempt.
        mesh (hoomd.mesh.Mesh): Mesh data structure.
        kT (float): Temperature of the simulation :math:`[\mathrm{energy}]`.
        forces (Sequence[hoomd.md.mesh.MeshPotential]): Sequence of mesh
          potentials applied to the updater. The default is an empty list.
        rounds_per_bond (int): Number of times each bond is selected on average
          in one update.
        selection_fraction (float): Fraction of the bonds selected in each round.

    `MeshDynamicalBonding` works directly with `hoomd.mesh.Mesh` to apply edge
    flips between neighboring triangles in the mesh. Each time it is triggered,
    the updater performs a number of rounds. In each round it selects a random
    subset of ``selection_fraction`` times the number of bonds (at least one
    bond) and drops all selected bonds that share a vertex of their two adjacent
    triangles with another selected bond. It then attempts to flip each of the
    remaining, independent bonds. The number of rounds is chosen such that each
    bond is selected ``rounds_per_bond`` times on average. The probability of
    flipping an edge :math:`ij` between the common vertices :math:`i` and
    :math:`j` of triangles :math:`ijk` and :math:`jil` to an edge :math:`kl`
    between :math:`k` and :math:`l` is:

    .. math::

        p_\mathrm{accept} =
        \begin{cases}
          \exp(-\beta (U(kl)-U(ij))) & U(kl) > U(ij) \\
          1 & \Delta U(kl) \le U(ij).\\
        \end{cases}

    To obtain energies :math:`U(ij)` and :math:`U(kl)` for the corresponding edge
    configurations, only the mesh potentials attached to the updater are
    considered.

    Note:
        Because dropped bonds are not attempted, the number of flip attempts per
        bond is smaller than ``rounds_per_bond``. A larger ``selection_fraction``
        needs fewer rounds but drops more bonds.

    Tip:
        Use `hoomd.mesh.Mesh.create_dynamical_bonding_updater` to construct a
        `MeshDynamicalBonding` instance.

    Attention:
        Use 'meshbond_dynamic' exclusions in `NeighborList` when applying this
        updater!

    Attention:
        `MeshDynamicalBonding` is NOT implemented for MPI parallel execution!


    {inherited}
    """

    def __init__(
        self,
        trigger,
        mesh,
        kT,
        forces=[],
        rounds_per_bond=3,
        selection_fraction=0.025,
    ):
        # initialize base class
        super().__init__(trigger)

        self._forces = syncedlist.SyncedList(
            MeshPotential, syncedlist._PartialGetAttr("_cpp_obj"), iterable=forces
        )

        validate_mesh = OnlyTypes(Mesh, allow_none=True)

        param_dict = ParameterDict(
            kT=float(kT),
            selection_fraction=OnlyTypes(float, preprocess=_selection_fraction),
            rounds_per_bond=OnlyTypes(int, preprocess=positive_int),
            mesh=validate_mesh,
        )

        param_dict["rounds_per_bond"] = rounds_per_bond
        param_dict["selection_fraction"] = selection_fraction

        param_dict["mesh"] = mesh
        self._param_dict.update(param_dict)

    def _attach_hook(self):
        # create the c++ mirror class

        if self._simulation.device.communicator.num_ranks == 1:
            if self.mesh._attached and self._simulation != self.mesh._simulation:
                warnings.warn(
                    f"{self} object is creating a new equivalent mesh structure."
                    f" This is happending since the force is moving to a new "
                    f"simulation. To suppress the warning explicitly set new mesh.",
                    RuntimeWarning,
                )
            self.mesh._attach(self._simulation)

            if isinstance(self._simulation.device, hoomd.device.CPU):
                cpp_cls = _md.MeshDynamicBondUpdater
            else:
                cpp_cls = _md.MeshDynamicBondUpdaterGPU

            self._cpp_obj = cpp_cls(
                self._simulation.state._cpp_sys_def,
                self.trigger,
                self.mesh._cpp_obj,
                self.rounds_per_bond,
                self.selection_fraction,
                self.kT,
            )

            self._forces._sync(self._simulation, self._cpp_obj.forces)

            super()._attach_hook()
        else:
            raise MPINotAvailableError(
                "MeshDynamicalBonding is not implemented for MPI"
            )

    def _detach_hook(self):
        self._forces._unsync()
        self.mesh._detach()

    @property
    def forces(self):
        """Returns the applied mesh potentials."""
        return self._forces

    @forces.setter
    def forces(self, value):
        self._forces.clear()
        self._forces.extend(value)


__all__ = [
    "ActiveRotationalDiffusion",
    "MeshDynamicalBonding",
    "ReverseNonequilibriumShearFlow",
    "ReversePerturbationFlow",
    "ZeroMomentum",
]
