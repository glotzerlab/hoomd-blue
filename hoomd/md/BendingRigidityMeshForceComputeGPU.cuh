// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "hoomd/BondedGroupData.cuh"
#include "hoomd/HOOMDMath.h"
#include "hoomd/Index1D.h"
#include "hoomd/ParticleData.cuh"

/*! \file BendingRigidityMeshForceComputeGPU.cuh
    \brief Declares GPU kernel code for calculating the bending rigidity forces. Used by
   BendingRigidityMeshForceComputeGPU.
*/

#ifndef __BENDINGRIGIDITYMESHFORCECOMPUTE_CUH__
#define __BENDINGRIGIDITYMESHFORCECOMPUTE_CUH__

namespace hoomd
    {
namespace md
    {
namespace kernel
    {

//! Kernel driver that computes the forces for BendingRigidityMeshForceComputeGPU
cudaError_t gpu_compute_bending_rigidity_force(Scalar4* d_force,
                                               Scalar* d_virial,
                                               const size_t virial_pitch,
                                               const unsigned int N,
                                               const Scalar4* d_pos,
                                               const unsigned int* d_rtag,
                                               const BoxDim& box,
                                               const group_storage<4>* blist,
                                               const Index2D blist_idx,
                                               const unsigned int* bpos_list,
                                               const unsigned int* n_bonds_list,
                                               Scalar* d_params,
                                               const unsigned int n_bond_type,
                                               int block_size);

//! Add the energy differences of the candidate flips for BendingRigidityMeshForceComputeGPU
cudaError_t gpu_compute_bending_rigidity_energy_diff(Scalar* d_energy_diff,
                                                     const unsigned int* d_candidates,
                                                     const unsigned int* d_flip_vertices,
                                                     const typeval_union* d_typeval,
                                                     const unsigned int* d_rtag,
                                                     const Scalar4* d_pos,
                                                     const BoxDim& box,
                                                     const Scalar* d_params,
                                                     const unsigned int n_bonds,
                                                     const unsigned int block_size);
    } // end namespace kernel
    } // end namespace md
    } // end namespace hoomd

#endif
