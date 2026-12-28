// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "hoomd/BondedGroupData.cuh"
#include "hoomd/BoxDim.h"
#include "hoomd/HOOMDMath.h"
#include "hoomd/Index1D.h"

/*! \file MeshDynamicBondUpdaterGPU.cuh
    \brief Declares the GPU kernels used by MeshDynamicBondUpdaterGPU.
*/

#ifndef __MESHDYNAMICBONDUPDATERGPU_CUH__
#define __MESHDYNAMICBONDUPDATERGPU_CUH__

namespace hoomd
    {
namespace md
    {
namespace kernel
    {
//! Select the bonds of a round and count the selected bonds on every vertex
cudaError_t gpu_mesh_flip_select_and_claim(unsigned int* d_selected,
                                       unsigned int* d_claims,
                                       const unsigned int n_claims,
                                       const group_storage<4>* d_bonds,
                                       const unsigned int n_bonds,
                                       const uint64_t timestep,
                                       const uint16_t seed,
                                       const unsigned int rank,
                                       const unsigned int round,
                                       const Scalar selection_fraction,
                                       const unsigned int block_size);

//! Set d_candidates[i] to 1 for selected bonds that are independent and can be flipped
cudaError_t gpu_mesh_flip_candidates(unsigned int* d_candidates,
                                     const unsigned int* d_selected,
                                     const unsigned int* d_claims,
                                     const group_storage<4>* d_bonds,
                                     const unsigned int n_bonds,
                                     const Scalar4* d_pos,
                                     const unsigned int* d_rtag,
                                     const BoxDim& box,
                                     const group_storage<4>* blist,
                                     const Index2D blist_idx,
                                     const unsigned int* bpos_list,
                                     const unsigned int* n_bonds_list,
                                     const unsigned int block_size);

//! Collect the triangles, bonds and vertices around every candidate bond
cudaError_t gpu_mesh_flip_neighbors(unsigned int* d_candidates,
                                    unsigned int* d_flip_vertices,
                                    unsigned int* d_flip_triangles,
                                    unsigned int* d_flip_bonds,
                                    const group_storage<4>* d_bonds,
                                    const group_storage<3>* d_triangles,
                                    const uint2* d_neigh_bonds,
                                    const uint3* d_neigh_triangles,
                                    const unsigned int n_bonds,
                                    const unsigned int block_size);

//! Flip all bonds with d_accepted[i] != 0 and update the mesh neighborhood
cudaError_t gpu_mesh_flip_apply(group_storage<4>* d_bonds,
                                group_storage<3>* d_triangles,
                                uint2* d_neigh_bonds,
                                uint3* d_neigh_triangles,
                                const unsigned int* d_accepted,
                                const unsigned int* d_flip_vertices,
                                const unsigned int* d_flip_triangles,
                                const unsigned int* d_flip_bonds,
                                const unsigned int n_bonds,
                                const unsigned int block_size);

    } // end namespace kernel
    } // end namespace md
    } // end namespace hoomd

#endif
