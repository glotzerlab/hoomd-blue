// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "MeshDynamicBondUpdater.h"
#include "hoomd/Autotuner.h"
#include "hoomd/GPUArray.h"

#include <cstdint>
#include <memory>

/*! \file MeshDynamicBondUpdaterGPU.h
    \brief Declares an updater that flips mesh bonds on the GPU
*/

#ifdef __NVCC__
#error This header cannot be compiled by nvcc
#endif

#pragma once

namespace hoomd
    {
namespace md
    {
//! Flips the bonds of a triangulated mesh on the GPU
class PYBIND11_EXPORT MeshDynamicBondUpdaterGPU : public MeshDynamicBondUpdater
    {
    public:
    //! Constructs the updater
    MeshDynamicBondUpdaterGPU(std::shared_ptr<SystemDefinition> sysdef,
                              std::shared_ptr<Trigger> trigger,
                              std::shared_ptr<MeshDefinition> mesh,
                              unsigned int rounds_per_bond,
                              Scalar selection_fraction,
                              Scalar T);

    //! Destructor
    virtual ~MeshDynamicBondUpdaterGPU();

    //! Flip bonds
    void update(uint64_t timestep) override;

    protected:
    GPUArray<unsigned int> m_claims;     //!< Number of selected bonds claiming each vertex tag
    GPUArray<unsigned int> m_selected;   //!< Nonzero if a bond is selected in the current round
    GPUArray<unsigned int> m_candidates; //!< Nonzero if a bond is an independent, valid flip
    GPUArray<Scalar> m_energy_diff;      //!< Energy difference of flipping each candidate

    std::shared_ptr<Autotuner<1>> m_tuner_select;    //!< Autotuner for the bond selection
    std::shared_ptr<Autotuner<1>> m_tuner_claim;     //!< Autotuner for claiming vertices
    std::shared_ptr<Autotuner<1>> m_tuner_candidate; //!< Autotuner for finding candidates
    std::shared_ptr<Autotuner<1>> m_tuner_flip;      //!< Autotuner for flipping bonds

    //! Resize the per bond and per vertex arrays to the current system size
    void resizeArrays();

    //! Select the bonds of a round
    void selectBonds(uint64_t timestep, unsigned int round);

    //! Count how many selected bonds claim each vertex
    void claimVertices();

    //! Keep the selected bonds that are independent and can be flipped
    void findCandidates();

    //! Sum the energy differences of all mesh potentials for the candidates
    void computeEnergyDifferences();

    //! Accept or reject the candidates and update the topology of the mesh
    void flipBonds(uint64_t timestep, unsigned int round);
    };

namespace detail
    {
//! Exports the MeshDynamicBondUpdaterGPU class to python
void export_MeshDynamicBondUpdaterGPU(pybind11::module& m);

    } // end namespace detail
    } // end namespace md
    } // end namespace hoomd
