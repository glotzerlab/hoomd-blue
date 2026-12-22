// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

/*! \file ActiveRotationalDiffusionUpdater.h
    \brief Declares an updater that actively diffuses particle orientations
*/

#ifdef __NVCC__
#error This header cannot be compiled by nvcc
#endif

#include "MeshForceCompute.h"
#include "hoomd/Integrator.h"
#include "hoomd/Updater.h"
#include "hoomd/Variant.h"

#include <array>
#include <cstdint>
#include <memory>
#include <pybind11/pybind11.h>

#pragma once

namespace hoomd
    {
namespace md
    {
/// Updates particle's orientations based on a given diffusion constant.
/** The updater accepts a variant rotational diffusion and updates the particle orientations of the
 * associated ActiveForceCompute's group (by calling m_active_force.rotationalDiffusion).
 *
 * Note: This was originally part of the ActiveForceCompute, and is separated to obey the idea that
 * force computes do not update the system directly, but updaters do. See GitHub issue (898). The
 * updater is just a shell that calls through to m_active_force due to the complexities of the logic
 * with the introduction of manifolds.
 *
 * If anyone has the time to do so, the implementation would be cleaner if moved to this updater.
 */
class PYBIND11_EXPORT MeshDynamicBondUpdater : public Updater
    {
    public:
    /// Constructor
    MeshDynamicBondUpdater(std::shared_ptr<SystemDefinition> sysdef,
                           std::shared_ptr<Trigger> trigger,
                           std::shared_ptr<MeshDefinition> mesh,
                           unsigned int rounds_per_bond,
                           Scalar selection_fraction,
                           Scalar T);

    /// Destructor
    virtual ~MeshDynamicBondUpdater();

    /// Update box interpolation based on provided timestep
    void update(uint64_t timestep) override;

    /// Get the list of force computes
    std::vector<std::shared_ptr<MeshForceCompute>>& getForces()
        {
        return m_forces;
        }

    Scalar getkT()
        {
        return 1.0 / m_inv_kT;
        };

    void setkT(Scalar T)
        {
        m_inv_kT = 1.0 / T;
        };

    unsigned int getRPB()
        {
        return m_rounds_per_bond;
        };

    void setRPB(unsigned int rounds_per_bond)
        {
        m_rounds_per_bond = rounds_per_bond;
        };

    Scalar getSF()
        {
        return m_selection_fraction;
        };

    void setSF(Scalar selection_fraction)
        {
        m_selection_fraction = selection_fraction;
        };

    protected:
    /// Key of the unordered vertex pair (ta, tb)
    uint64_t getBondPairKey(unsigned int ta, unsigned int tb) const
        {
        return (static_cast<uint64_t>(std::min(ta, tb)) << 32)
               | static_cast<uint64_t>(std::max(ta, tb));
        };

    /// Collect the triangles, bonds and vertices around bond i that are involved in its flip
    static bool findFlipNeighborhood(unsigned int i,
                                     const typename MeshBond::members_t* h_bonds,
                                     const typename Angle::members_t* h_triangles,
                                     const uint2* h_neigh_bonds,
                                     const uint3* h_neigh_triags,
                                     std::array<unsigned int, 6>& tr_idx,
                                     std::array<unsigned int, 4>& b_idx,
                                     std::array<unsigned int, 8>& v_idx);

    /// List of all the force computes
    std::vector<std::shared_ptr<MeshForceCompute>> m_forces;
    std::shared_ptr<MeshDefinition> m_mesh; //!< Active force to call rotationalDiffusion on

    unsigned int m_rounds_per_bond;
    Scalar m_selection_fraction;
    Scalar m_inv_kT;
    };

namespace detail
    {
/// Export the ActiveRotationalDiffusionUpdater to python
void export_MeshDynamicBondUpdater(pybind11::module& m);

    } // end namespace detail
    } // end namespace md
    } // end namespace hoomd
