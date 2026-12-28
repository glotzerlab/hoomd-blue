// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "MeshDynamicBondUpdaterGPU.cuh"
#include "hoomd/RNGIdentifiers.h"
#include "hoomd/RandomNumbers.h"

/*! \file MeshDynamicBondUpdaterGPU.cu
    \brief Defines the GPU kernels used by MeshDynamicBondUpdaterGPU.
*/

namespace hoomd
    {
namespace md
    {
namespace kernel
    {
//! Select every bond with probability selection_fraction and let it claim its four vertices
__global__ void gpu_mesh_flip_select_and_claim_kernel(unsigned int* d_selected,
                                                  unsigned int* d_claims,
                                                  const group_storage<4>* d_bonds,
                                                  const unsigned int n_bonds,
                                                  const uint64_t timestep,
                                                  const uint16_t seed,
                                                  const unsigned int rank,
                                                  const unsigned int round,
                                                  const Scalar selection_fraction)
    {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_bonds)
        return;

    hoomd::RandomGenerator rng(
        hoomd::Seed(hoomd::RNGIdentifier::MeshDynamicBondUpdateOrder, timestep, seed),
        hoomd::Counter(i, round, rank));
    hoomd::UniformDistribution<Scalar> uniform(0, Scalar(1));

    if(uniform(rng) < selection_fraction)
	{
        d_selected[i] = 1;
	}
    else
	{
        d_selected[i] = 0;
        return;
	}

    const group_storage<4> bond = d_bonds[i];
    for (unsigned int k = 0; k < 4; k++)
        atomicAdd(&d_claims[bond.tag[k]], 1);
    }

//! Find the selected bonds that are independent and can be flipped
__global__ void gpu_mesh_flip_candidates_kernel(unsigned int* d_candidates,
                                                const unsigned int* d_selected,
                                                const unsigned int* d_claims,
                                                const group_storage<4>* d_bonds,
                                                const unsigned int n_bonds,
                                                const Scalar4* d_pos,
                                                const unsigned int* d_rtag,
                                                const BoxDim box,
                                                const group_storage<4>* blist,
                                                const Index2D blist_idx,
                                                const unsigned int* bpos_list,
                                                const unsigned int* n_bonds_list)
    {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_bonds)
        return;

    d_candidates[i] = 0;
    if (!d_selected[i])
        return;

    const group_storage<4> bond = d_bonds[i];

    // bonds on the boundary of the mesh cannot be flipped
    if (bond.tag[2] == bond.tag[3])
        return;

    // no other selected bond may share a vertex
    for (unsigned int k = 0; k < 4; k++)
        {
        if (d_claims[bond.tag[k]] != 1)
            return;
        }

    const unsigned int idx_c = d_rtag[bond.tag[2]];
    const unsigned int idx_d = d_rtag[bond.tag[3]];

    // the new bond may not be longer than a quarter of the box
    const Scalar4 pos_c = d_pos[idx_c];
    const Scalar4 pos_d = d_pos[idx_d];
    const Scalar3 max_length = box.getL() / Scalar(4.0);
    const Scalar3 dcd = make_scalar3(pos_c.x - pos_d.x, pos_c.y - pos_d.y, pos_c.z - pos_d.z);
    if (dcd.x > max_length.x || dcd.x < -max_length.x || dcd.y > max_length.y
        || dcd.y < -max_length.y || dcd.z > max_length.z || dcd.z < -max_length.z)
        return;

    // the two vertices of the new bond may not be connected already
    const unsigned int n_bonds_c = n_bonds_list[idx_c];
    for (unsigned int n = 0; n < n_bonds_c; n++)
        {
        // only bonds that have c as an end point, not as an opposite vertex
        if (bpos_list[blist_idx(idx_c, n)] > 1)
            continue;
        if (blist[blist_idx(idx_c, n)].idx[0] == idx_d)
            return;
        }

    d_candidates[i] = 1;
    }

//! Collect the triangles, bonds and vertices around every candidate bond
__global__ void gpu_mesh_flip_neighbors_kernel(unsigned int* d_candidates,
                                               unsigned int* d_flip_vertices,
                                               unsigned int* d_flip_triangles,
                                               unsigned int* d_flip_bonds,
                                               const group_storage<4>* d_bonds,
                                               const group_storage<3>* d_triangles,
                                               const uint2* d_neigh_bonds,
                                               const uint3* d_neigh_triangles,
                                               const unsigned int n_bonds)
    {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_bonds || !d_candidates[i])
        return;

    unsigned int tr_idx[6];
    unsigned int b_idx[4];
    unsigned int v_idx[8];

    for (unsigned int k = 0; k < 4; k++)
        v_idx[k] = d_bonds[i].tag[k];

    const unsigned int tag_a = v_idx[0];
    const unsigned int tag_d = v_idx[3];

    tr_idx[0] = d_neigh_bonds[i].x;
    tr_idx[1] = d_neigh_bonds[i].y;
    for (unsigned int j = 0; j < 3; j++)
        {
        if (d_triangles[d_neigh_bonds[i].x].tag[j] == tag_d)
            {
            tr_idx[0] = d_neigh_bonds[i].y;
            tr_idx[1] = d_neigh_bonds[i].x;
            break;
            }
        }

    unsigned int counter = 4;
    for (unsigned int j = 0; j < 2; ++j)
        {
        unsigned int bic = d_neigh_triangles[tr_idx[j]].x;
        unsigned int bic2 = d_neigh_triangles[tr_idx[j]].y;
        if (bic == i)
            {
            bic = bic2;
            bic2 = d_neigh_triangles[tr_idx[j]].z;
            }
        else if (bic2 == i)
            {
            bic2 = d_neigh_triangles[tr_idx[j]].z;
            }

        if (d_bonds[bic].tag[0] == tag_a || d_bonds[bic].tag[1] == tag_a)
            {
            b_idx[2 * j] = bic;
            b_idx[2 * j + 1] = bic2;
            }
        else
            {
            b_idx[2 * j + 1] = bic;
            b_idx[2 * j] = bic2;
            }

        for (unsigned int k = 0; k < 2; ++k)
            {
            unsigned int tic = d_neigh_bonds[b_idx[2 * j + k]].x;
            if (tic == tr_idx[j])
                tic = d_neigh_bonds[b_idx[2 * j + k]].y;

            // the surrounding triangles have to be distinct
            for (unsigned int kk = 2; kk < counter - 2; kk++)
                {
                if (tic == tr_idx[kk])
                    {
                    d_candidates[i] = 0;
                    return;
                    }
                }

            unsigned int vertex = 1;
            unsigned int tag = d_triangles[tic].tag[0];
            while (tag == v_idx[k] || tag == v_idx[2 + j])
                {
                tag = d_triangles[tic].tag[vertex];
                vertex++;
                }
            v_idx[counter] = tag;
            tr_idx[counter - 2] = tic;
            counter++;
            }
        }

    for (unsigned int k = 0; k < 8; k++)
        d_flip_vertices[k * n_bonds + i] = v_idx[k];
    for (unsigned int k = 0; k < 6; k++)
        d_flip_triangles[k * n_bonds + i] = tr_idx[k];
    for (unsigned int k = 0; k < 4; k++)
        d_flip_bonds[k * n_bonds + i] = b_idx[k];
    }

//! Flip the accepted bonds
/*! The accepted bonds do not share any vertex, so every thread writes different entries of the
    topology arrays. The neighborhoods are the output of gpu_mesh_flip_neighbors_kernel.
*/
__global__ void gpu_mesh_flip_apply_kernel(group_storage<4>* d_bonds,
                                           group_storage<3>* d_triangles,
                                           uint2* d_neigh_bonds,
                                           uint3* d_neigh_triangles,
                                           const unsigned int* d_accepted,
                                           const unsigned int* d_flip_vertices,
                                           const unsigned int* d_flip_triangles,
                                           const unsigned int* d_flip_bonds,
                                           const unsigned int n_bonds)
    {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_bonds || !d_accepted[i])
        return;

    unsigned int tr_idx[6];
    unsigned int b_idx[4];
    unsigned int v_idx[8];
    for (unsigned int k = 0; k < 8; k++)
        v_idx[k] = d_flip_vertices[k * n_bonds + i];
    for (unsigned int k = 0; k < 6; k++)
        tr_idx[k] = d_flip_triangles[k * n_bonds + i];
    for (unsigned int k = 0; k < 4; k++)
        b_idx[k] = d_flip_bonds[k * n_bonds + i];

    // flip the bond
    if (v_idx[2] > v_idx[3])
        {
        d_bonds[i].tag[0] = v_idx[3];
        d_bonds[i].tag[1] = v_idx[2];
        d_bonds[i].tag[2] = v_idx[0];
        d_bonds[i].tag[3] = v_idx[1];
        }
    else
        {
        d_bonds[i].tag[0] = v_idx[2];
        d_bonds[i].tag[1] = v_idx[3];
        d_bonds[i].tag[2] = v_idx[1];
        d_bonds[i].tag[3] = v_idx[0];
        }

    // update the triangles associated with the bond
    d_triangles[tr_idx[0]].tag[0] = v_idx[0];
    d_triangles[tr_idx[0]].tag[1] = v_idx[3];
    d_triangles[tr_idx[0]].tag[2] = v_idx[2];

    d_triangles[tr_idx[1]].tag[0] = v_idx[1];
    d_triangles[tr_idx[1]].tag[1] = v_idx[2];
    d_triangles[tr_idx[1]].tag[2] = v_idx[3];

    if (d_bonds[b_idx[0]].tag[2] == v_idx[4])
        d_bonds[b_idx[0]].tag[3] = v_idx[3];
    else
        d_bonds[b_idx[0]].tag[2] = v_idx[3];

    if (d_bonds[b_idx[1]].tag[2] == v_idx[5])
        d_bonds[b_idx[1]].tag[3] = v_idx[3];
    else
        d_bonds[b_idx[1]].tag[2] = v_idx[3];

    if (d_bonds[b_idx[2]].tag[2] == v_idx[6])
        d_bonds[b_idx[2]].tag[3] = v_idx[2];
    else
        d_bonds[b_idx[2]].tag[2] = v_idx[2];

    if (d_bonds[b_idx[3]].tag[2] == v_idx[7])
        d_bonds[b_idx[3]].tag[3] = v_idx[2];
    else
        d_bonds[b_idx[3]].tag[2] = v_idx[2];

	d_neigh_bonds[b_idx[0]].x = tr_idx[0];
	d_neigh_bonds[b_idx[0]].y = tr_idx[2];

	d_neigh_bonds[b_idx[2]].x = tr_idx[0];
	d_neigh_bonds[b_idx[2]].y = tr_idx[4];

	d_neigh_bonds[b_idx[1]].x = tr_idx[1];
	d_neigh_bonds[b_idx[1]].y = tr_idx[3];

	d_neigh_bonds[b_idx[3]].x = tr_idx[1];
	d_neigh_bonds[b_idx[3]].y = tr_idx[5];

	// Update bond neighbors list for the two triangles
	d_neigh_triangles[tr_idx[0]].x = i;
	d_neigh_triangles[tr_idx[0]].y = b_idx[0];
	d_neigh_triangles[tr_idx[0]].z = b_idx[2];

	d_neigh_triangles[tr_idx[1]].x = i;
	d_neigh_triangles[tr_idx[1]].y = b_idx[1];
	d_neigh_triangles[tr_idx[1]].z = b_idx[3];
    }

//! Limit the block size to the maximum the kernel supports
template<class Kernel> static unsigned int run_block_size(Kernel kernel, unsigned int block_size)
    {
    cudaFuncAttributes attributes;
    cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel));
    return min(block_size, static_cast<unsigned int>(attributes.maxThreadsPerBlock));
    }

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
                                       const unsigned int block_size)
    {
    cudaMemset(d_claims, 0, sizeof(unsigned int) * n_claims);

    unsigned int max_block_size;
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, (const void*)gpu_mesh_flip_select_and_claim_kernel);
    max_block_size = attr.maxThreadsPerBlock;

    unsigned int run_block_size = min(block_size, max_block_size);
    gpu_mesh_flip_select_and_claim_kernel<<<n_bonds / run_block_size + 1, run_block_size>>>(d_selected,
                                                                    d_claims,
                                                                    d_bonds,
                                                                    n_bonds,
                                                                    timestep,
                                                                    seed,
                                                                    rank,
                                                                    round,
                                                                    selection_fraction);
    return cudaSuccess;
    }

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
                                     const unsigned int block_size)
    {
    unsigned int max_block_size;
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, (const void*)gpu_mesh_flip_candidates_kernel);
    max_block_size = attr.maxThreadsPerBlock;

    unsigned int run_block_size = min(block_size, max_block_size);
    gpu_mesh_flip_candidates_kernel<<<n_bonds / run_block_size + 1, run_block_size>>>(d_candidates,
                                                                  d_selected,
                                                                  d_claims,
                                                                  d_bonds,
                                                                  n_bonds,
                                                                  d_pos,
                                                                  d_rtag,
                                                                  box,
                                                                  blist,
                                                                  blist_idx,
                                                                  bpos_list,
                                                                  n_bonds_list);
    return cudaSuccess;
    }

cudaError_t gpu_mesh_flip_neighbors(unsigned int* d_candidates,
                                    unsigned int* d_flip_vertices,
                                    unsigned int* d_flip_triangles,
                                    unsigned int* d_flip_bonds,
                                    const group_storage<4>* d_bonds,
                                    const group_storage<3>* d_triangles,
                                    const uint2* d_neigh_bonds,
                                    const uint3* d_neigh_triangles,
                                    const unsigned int n_bonds,
                                    const unsigned int block_size)
    {
    unsigned int max_block_size;
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, (const void*)gpu_mesh_flip_neighbors_kernel);
    max_block_size = attr.maxThreadsPerBlock;

    unsigned int run_block_size = min(block_size, max_block_size);
    gpu_mesh_flip_neighbors_kernel<<<n_bonds / run_block_size + 1, run_block_size>>>(
        d_candidates,
        d_flip_vertices,
        d_flip_triangles,
        d_flip_bonds,
        d_bonds,
        d_triangles,
        d_neigh_bonds,
        d_neigh_triangles,
        n_bonds);
    return cudaSuccess;
    }

cudaError_t gpu_mesh_flip_apply(group_storage<4>* d_bonds,
                                group_storage<3>* d_triangles,
                                uint2* d_neigh_bonds,
                                uint3* d_neigh_triangles,
                                const unsigned int* d_accepted,
                                const unsigned int* d_flip_vertices,
                                const unsigned int* d_flip_triangles,
                                const unsigned int* d_flip_bonds,
                                const unsigned int n_bonds,
                                const unsigned int block_size)
    {
    unsigned int max_block_size;
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, (const void*)gpu_mesh_flip_apply_kernel);
    max_block_size = attr.maxThreadsPerBlock;

    unsigned int run_block_size = min(block_size, max_block_size);
    gpu_mesh_flip_apply_kernel<<<n_bonds / run_block_size + 1, run_block_size>>>(d_bonds,
                                                             d_triangles,
                                                             d_neigh_bonds,
                                                             d_neigh_triangles,
                                                             d_accepted,
                                                             d_flip_vertices,
                                                             d_flip_triangles,
                                                             d_flip_bonds,
                                                             n_bonds);
    return cudaSuccess;
    }

    } // end namespace kernel
    } // end namespace md
    } // end namespace hoomd
