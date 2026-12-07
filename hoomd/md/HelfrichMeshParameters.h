// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "hoomd/HOOMDMath.h"

#ifndef __NVCC__
#include <pybind11/pybind11.h>
#endif

#pragma once

// HELFRICH_HOSTDEVICE is __host__ __device__ in nvcc and blank in the host compiler
#ifdef __NVCC__
#define HELFRICH_HOSTDEVICE __host__ __device__
#else
#define HELFRICH_HOSTDEVICE
#endif

namespace hoomd
    {
namespace md
    {
struct helfrich_param_t
    {
    Scalar k;
    Scalar H0;

#ifndef __NVCC__
    helfrich_param_t() : k(0), H0(0) { }

    helfrich_param_t(pybind11::dict params)
        : k(params["k"].cast<Scalar>()), H0(params["H0"].cast<Scalar>())
        {
        }

    pybind11::dict asDict()
        {
        pybind11::dict v;
        v["k"] = k;
        v["H0"] = H0;
        return v;
        }
#endif
    }
#if HOOMD_LONGREAL_SIZE == 32
    __attribute__((aligned(4)));
#else
    __attribute__((aligned(8)));
#endif

constexpr Scalar helfrich_small_sin = Scalar(0.001);

HELFRICH_HOSTDEVICE inline Scalar2 CosInvSinAngle(const Scalar3& u, const Scalar3& v)
    {
    Scalar cos_theta = u.x * v.x + u.y * v.y + u.z * v.z;
    if (cos_theta > Scalar(1.0))
        cos_theta = Scalar(1.0);
    if (cos_theta < Scalar(-1.0))
        cos_theta = Scalar(-1.0);

    Scalar sin_theta = fast::sqrt(Scalar(1.0) - cos_theta * cos_theta);
    if (sin_theta < helfrich_small_sin)
        sin_theta = helfrich_small_sin;

    return make_scalar2(cos_theta, Scalar(1.0) / sin_theta);
    }

    } // namespace md
    } // namespace hoomd

#undef HELFRICH_HOSTDEVICE
