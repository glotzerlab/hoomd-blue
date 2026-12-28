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
    GPUArray<unsigned int> m_candidates; //!< Nonzero if a bond is a candidate or accepted

    GPUArray<unsigned int> m_flip_vertices;  //!< 8 vertex tags around every candidate bond
    GPUArray<unsigned int> m_flip_triangles; //!< 6 triangles around every candidate bond
    GPUArray<unsigned int> m_flip_bonds;     //!< 4 bonds around every candidate bond

    GPUArray<Scalar> m_energy_diff; //!< Energy differences computed on the GPU for every bond

    std::shared_ptr<Autotuner<1>> m_tuner_select;    //!< Autotuner for selecting and claiming
    std::shared_ptr<Autotuner<1>> m_tuner_candidate; //!< Autotuner for finding candidates
    std::shared_ptr<Autotuner<1>> m_tuner_neighbors; //!< Autotuner for the neighborhoods
    std::shared_ptr<Autotuner<1>> m_tuner_flip;      //!< Autotuner for flipping bonds

    //! Resize the per bond and per vertex arrays to the current system size
    void resizeArrays();

    //! Select the bonds of a round and count how many of them claim each vertex
    void selectBonds(uint64_t timestep, unsigned int round);

    //! Keep the selected bonds that are independent and can be flipped
    void findCandidates();

    //! Collect the triangles, bonds and vertices around the candidates
    void findNeighborhoods();

    //! Sum the energy differences of the potentials that compute them on the GPU
    void computeEnergyDiffs();

    //! Accept or reject the candidates on the host, returns the number of accepted flips
    unsigned int acceptFlips(uint64_t timestep, unsigned int round);

    //! Update the topology of the mesh for the accepted bonds
    void flipBonds();
    };

namespace detail
    {
//! Exports the MeshDynamicBondUpdaterGPU class to python
void export_MeshDynamicBondUpdaterGPU(pybind11::module& m);

    } // end namespace detail
    } // end namespace md
    } // end namespace hoomd
