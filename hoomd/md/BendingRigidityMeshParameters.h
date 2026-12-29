// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "hoomd/BoxDim.h"
#include "hoomd/HOOMDMath.h"

#include <cfloat>

#pragma once

#ifdef __NVCC__
#define BENDINGRIGIDITY_HOSTDEVICE __host__ __device__
#else
#define BENDINGRIGIDITY_HOSTDEVICE
#endif

/*! \file BendingRigidityMeshParameters.h
    \brief Bending rigidity energies shared by the CPU and GPU code
*/

namespace hoomd
    {
namespace md
    {
//! Bending energy of the bond a-b between the triangles abc and abd
BENDINGRIGIDITY_HOSTDEVICE inline Scalar bendingRigidityEnergy(const Scalar3& pos_a,
                                                               const Scalar3& pos_b,
                                                               const Scalar3& pos_c,
                                                               const Scalar3& pos_d,
                                                               const BoxDim& box,
                                                               const Scalar K)
    {
    const Scalar3 dab = box.minImage(pos_a - pos_b);
    const Scalar3 dac = box.minImage(pos_a - pos_c);
    const Scalar3 dad = box.minImage(pos_a - pos_d);

    Scalar3 z1;
    z1.x = dab.y * dac.z - dab.z * dac.y;
    z1.y = dab.z * dac.x - dab.x * dac.z;
    z1.z = dab.x * dac.y - dab.y * dac.x;

    Scalar3 z2;
    z2.x = dad.y * dab.z - dad.z * dab.y;
    z2.y = dad.z * dab.x - dad.x * dab.z;
    z2.z = dad.x * dab.y - dad.y * dab.x;

    const Scalar n1 = z1.x * z1.x + z1.y * z1.y + z1.z * z1.z;
    const Scalar n2 = z2.x * z2.x + z2.y * z2.y + z2.z * z2.z;

    if (n1 == 0 || n2 == 0)
        return DBL_MAX;

    const Scalar z1z2 = z1.x * z2.x + z1.y * z2.y + z1.z * z2.z;
    const Scalar cosinus = z1z2 * fast::rsqrt(n1 * n2);

    return K * 0.5 * (1 - cosinus);
    }

//! Energy difference of the flipped bond itself
BENDINGRIGIDITY_HOSTDEVICE inline Scalar bendingRigidityEnergyDiff(const Scalar3& pos_a,
                                                                   const Scalar3& pos_b,
                                                                   const Scalar3& pos_c,
                                                                   const Scalar3& pos_d,
                                                                   const BoxDim& box,
                                                                   const Scalar K)
    {
    const Scalar energy_old = bendingRigidityEnergy(pos_a, pos_b, pos_c, pos_d, box, K);
    const Scalar energy_new = bendingRigidityEnergy(pos_c, pos_d, pos_b, pos_a, box, K);

    return energy_new - energy_old;
    }

//! Energy difference of the four bonds surrounding the flipped bond
BENDINGRIGIDITY_HOSTDEVICE inline Scalar
bendingRigidityEnergyDiffSurrounding(const Scalar3& pos_a,
                                     const Scalar3& pos_b,
                                     const Scalar3& pos_c,
                                     const Scalar3& pos_d,
                                     const Scalar3& pos_e,
                                     const Scalar3& pos_f,
                                     const Scalar3& pos_g,
                                     const Scalar3& pos_h,
                                     const BoxDim& box,
                                     const Scalar K)
    {
    Scalar energy_new = bendingRigidityEnergy(pos_a, pos_c, pos_e, pos_d, box, K);
    energy_new += bendingRigidityEnergy(pos_c, pos_b, pos_f, pos_d, box, K);
    energy_new += bendingRigidityEnergy(pos_a, pos_d, pos_c, pos_g, box, K);
    energy_new += bendingRigidityEnergy(pos_d, pos_b, pos_c, pos_h, box, K);

    Scalar energy_old = bendingRigidityEnergy(pos_a, pos_c, pos_e, pos_b, box, K);
    energy_old += bendingRigidityEnergy(pos_c, pos_b, pos_f, pos_a, box, K);
    energy_old += bendingRigidityEnergy(pos_a, pos_d, pos_b, pos_g, box, K);
    energy_old += bendingRigidityEnergy(pos_d, pos_b, pos_a, pos_h, box, K);

    return energy_new - energy_old;
    }

    } // end namespace md
    } // end namespace hoomd

#undef BENDINGRIGIDITY_HOSTDEVICE
