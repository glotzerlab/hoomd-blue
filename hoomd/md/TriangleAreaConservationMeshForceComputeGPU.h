// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "AreaConservationMeshForceComputeGPU.cuh"
#include "TriangleAreaConservationMeshForceCompute.h"
#include "TriangleAreaConservationMeshForceComputeGPU.cuh"
#include "hoomd/Autotuner.h"

#include <memory>

/*! \file TriangleAreaConservationMeshForceComputeGPU.h
    \brief Declares a class for computing the triangle area conservation energy forces on the GPU
*/

#ifdef __NVCC__
#error This header cannot be compiled by nvcc
#endif

#ifndef __TRIANGLEAREACONSERVATIONMESHFORCECOMPUTE_GPU_H__
#define __TRIANGLEAREACONSERVATIONMESHFORCECOMPUTE_GPU_H__

namespace hoomd
    {
namespace md
    {

//! Computes triangle area conservation energy forces on the mesh on the GPU
/*! TriangleAreaConservation energy forces are computed on every particle in a mesh.

    \ingroup computes

*/
class PYBIND11_EXPORT TriangleAreaConservationMeshForceComputeGPU
    : public TriangleAreaConservationMeshForceCompute
    {
    public:
    //! Constructs the compute
    TriangleAreaConservationMeshForceComputeGPU(std::shared_ptr<SystemDefinition> sysdef,
                                                std::shared_ptr<MeshDefinition> meshdef);

    virtual pybind11::array_t<Scalar> getArea()
        {
        computeArea();
        ArrayHandle<Scalar> h_area(m_area, access_location::host, access_mode::read);
        return pybind11::array(m_mesh_data->getMeshTriangleData()->getNTypes(), h_area.data);
        }

    bool hasEnergyDiffGPU() override
        {
        return true;
        }

    void addEnergyDiffGPU(const GPUArray<Scalar>& energy_diff,
                          const GPUArray<unsigned int>& candidates,
                          const GPUArray<unsigned int>& flip_vertices) override;

    protected:
    unsigned int m_block_size; //!< block size for partial sum memory
    unsigned int m_num_blocks; //!< number of memory blocks reserved for partial sum memory

    std::shared_ptr<Autotuner<1>> m_tuner; //!< Autotuner for block size
    std::shared_ptr<Autotuner<1>> m_tuner_energy_diff; //!< Autotuner for the energy differences
    GPUArray<unsigned int> m_flags;        //!< Flags set during the kernel execution

    GPUArray<Scalar> m_partial_sum; //!< memory space for partial sum over area
    GPUArray<Scalar> m_sum;         //!< memory space for sum over area

    //! Actually compute the forces
    void computeForces(uint64_t timestep) override;

    virtual void computeArea();
    };

namespace detail
    {
//! Exports the TriangleAreaConservationMeshForceComputeGPU class to python
void export_TriangleAreaConservationMeshForceComputeGPU(pybind11::module& m);

    } // end namespace detail
    } // end namespace md
    } // end namespace hoomd

#endif
