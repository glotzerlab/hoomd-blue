// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "hoomd/HOOMDMath.h"

#ifndef __NVCC__
#include <pybind11/pybind11.h>
#endif

#include <cfloat>

#pragma once

#ifdef __NVCC__
#define TRIANGLEAREA_HOSTDEVICE __host__ __device__
#else
#define TRIANGLEAREA_HOSTDEVICE
#endif

namespace hoomd
    {
namespace md
    {

struct triangle_area_conservation_param_t
    {
    Scalar k;
    Scalar A0;

#ifndef __NVCC__
    triangle_area_conservation_param_t() : k(0), A0(0) { }

    triangle_area_conservation_param_t(pybind11::dict params)
        : k(params["k"].cast<Scalar>()), A0(params["A0"].cast<Scalar>())
        {
        }

    pybind11::dict asDict()
        {
        pybind11::dict v;
        v["k"] = k;
        v["A0"] = A0;
        return v;
        }
#endif
    }
#if HOOMD_LONGREAL_SIZE == 32
    __attribute__((aligned(4)));
#else
    __attribute__((aligned(8)));
#endif

//! Energy difference of the triangle area conservation potential for the flip of a bond
TRIANGLEAREA_HOSTDEVICE inline Scalar
triangleAreaEnergyDiff(const Scalar3& dac,
                       const Scalar3& dad,
                       const Scalar3& dbc,
                       const Scalar3& dbd,
                       const triangle_area_conservation_param_t& params)
    {
    const Scalar rac = sqrt(dac.x * dac.x + dac.y * dac.y + dac.z * dac.z);
    const Scalar rad = sqrt(dad.x * dad.x + dad.y * dad.y + dad.z * dad.z);
    const Scalar rbc = sqrt(dbc.x * dbc.x + dbc.y * dbc.y + dbc.z * dbc.z);
    const Scalar rbd = sqrt(dbd.x * dbd.x + dbd.y * dbd.y + dbd.z * dbd.z);

    const Scalar3 nac = dac / rac;
    const Scalar3 nad = dad / rad;
    const Scalar3 nbc = dbc / rbc;
    const Scalar3 nbd = dbd / rbd;

    Scalar c_caad = nac.x * nad.x + nac.y * nad.y + nac.z * nad.z;
    if (c_caad > 1.0)
        c_caad = 1.0;
    if (c_caad < -1.0)
        c_caad = -1.0;
    Scalar s_caad = sqrt(1.0 - c_caad * c_caad);

    Scalar c_cbbd = nbc.x * nbd.x + nbc.y * nbd.y + nbc.z * nbd.z;
    if (c_cbbd > 1.0)
        c_cbbd = 1.0;
    if (c_cbbd < -1.0)
        c_cbbd = -1.0;
    Scalar s_cbbd = sqrt(1.0 - c_cbbd * c_cbbd);

    if (s_caad == 0 || s_cbbd == 0)
        return DBL_MAX;

    Scalar c_accb = nac.x * nbc.x + nac.y * nbc.y + nac.z * nbc.z;
    if (c_accb > 1.0)
        c_accb = 1.0;
    if (c_accb < -1.0)
        c_accb = -1.0;
    Scalar s_accb = sqrt(1.0 - c_accb * c_accb);

    Scalar c_addb = nad.x * nbd.x + nad.y * nbd.y + nad.z * nbd.z;
    if (c_addb > 1.0)
        c_addb = 1.0;
    if (c_addb < -1.0)
        c_addb = -1.0;
    Scalar s_addb = sqrt(1.0 - c_addb * c_addb);

    const Scalar area_old1 = rac * rbc * s_accb / 2.0 - params.A0;
    const Scalar area_old2 = rad * rbd * s_addb / 2.0 - params.A0;

    const Scalar area_new1 = rac * rad * s_caad / 2.0 - params.A0;
    const Scalar area_new2 = rbc * rbd * s_cbbd / 2.0 - params.A0;

    return params.k / (2.0 * params.A0)
           * (area_new1 * area_new1 + area_new2 * area_new2 - area_old1 * area_old1
              - area_old2 * area_old2);
    }

    } // namespace md
    } // namespace hoomd

#undef TRIANGLEAREA_HOSTDEVICE
