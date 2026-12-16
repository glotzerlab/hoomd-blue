// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "HelfrichMeshForceCompute.h"
#include "BendingRigidityMeshForceCompute.h"

#include <iostream>
#include <stdexcept>

using namespace std;

// SMALL a relatively small number
#define SMALL Scalar(0.001)

/*! \file HelfrichMeshForceCompute.cc
    \brief Contains code for the HelfrichMeshForceCompute class
*/

namespace hoomd
    {
namespace md
    {
/*! \param sysdef System to compute forces on
    \param meshdef Mesh triangulation
    \post Memory is allocated, and forces are zeroed.
*/
HelfrichMeshForceCompute::HelfrichMeshForceCompute(std::shared_ptr<SystemDefinition> sysdef,
                                                   std::shared_ptr<MeshDefinition> meshdef)
    : MeshForceCompute(sysdef, meshdef)
    {
    m_exec_conf->msg->notice(5) << "Constructing HelfrichMeshForceCompute" << endl;

    checkMeshOrientation();

    // allocate the parameters
    GPUArray<Scalar> params(m_mesh_data->getMeshBondData()->getNTypes(), m_exec_conf);
    m_params.swap(params);

    // allocate memory for the per-type normal verctors
    GPUArray<Scalar3> tmp_sigma_dash(m_pdata->getMaxN(), m_exec_conf);

    m_sigma_dash.swap(tmp_sigma_dash);

    // allocate memory for the per-type normal verctors
    GPUArray<Scalar> tmp_sigma(m_pdata->getMaxN(), m_exec_conf);

    m_sigma.swap(tmp_sigma);

#ifdef ENABLE_MPI
    if (m_sysdef->isDomainDecomposed())
        {
        auto comm_weak = m_sysdef->getCommunicator();
        assert(comm_weak.lock());
        m_comm = comm_weak.lock();
        }
#endif
    }

HelfrichMeshForceCompute::~HelfrichMeshForceCompute()
    {
    m_exec_conf->msg->notice(5) << "Destroying HelfrichMeshForceCompute" << endl;
    }

void HelfrichMeshForceCompute::checkMeshOrientation() const
    {
    if (!m_mesh_data->isOriented())
        throw runtime_error("mesh.bending.Helfrich requires a consistently oriented mesh.");
    }

void HelfrichMeshForceCompute::compute(uint64_t timestep)
    {
    checkMeshOrientation();
    ForceCompute::compute(timestep);
    }

/*! \param type Type of the angle to set parameters for
    \param K Stiffness parameter for the force computation

    Sets parameters for the potential of a particular angle type
*/
void HelfrichMeshForceCompute::setParams(unsigned int type, Scalar K)
    {
    ArrayHandle<Scalar> h_params(m_params, access_location::host, access_mode::readwrite);
    h_params.data[type] = K;

    // check for some silly errors a user could make
    if (K <= 0)
        m_exec_conf->msg->warning() << "helfrich: specified K <= 0" << endl;
    }

void HelfrichMeshForceCompute::setParamsPython(std::string type, pybind11::dict params)
    {
    auto typ = m_mesh_data->getMeshBondData()->getTypeByName(type);
    auto _params = bending_params(params);
    setParams(typ, _params.k);
    }

pybind11::dict HelfrichMeshForceCompute::getParams(std::string type)
    {
    auto typ = m_mesh_data->getMeshBondData()->getTypeByName(type);
    if (typ >= m_mesh_data->getMeshBondData()->getNTypes())
        {
        m_exec_conf->msg->error() << "mesh.helfrich: Invalid mesh type specified" << endl;
        throw runtime_error("Error setting parameters in HelfrichMeshForceCompute");
        }
    ArrayHandle<Scalar> h_params(m_params, access_location::host, access_mode::read);
    pybind11::dict params;
    params["k"] = h_params.data[typ];
    return params;
    }

void HelfrichMeshForceCompute::resizeSigmaArrays()
    {
    const size_t n_tot = m_pdata->getN() + m_pdata->getNGhosts();

    // sigma is recomputed in every time step, so the old values can be discarded
    if (m_sigma.getNumElements() < n_tot)
        {
        GPUArray<Scalar> tmp_sigma(m_pdata->getMaxN(), m_exec_conf);
        m_sigma.swap(tmp_sigma);
        }

    if (m_sigma_dash.getNumElements() < n_tot)
        {
        GPUArray<Scalar3> tmp_sigma_dash(m_pdata->getMaxN(), m_exec_conf);
        m_sigma_dash.swap(tmp_sigma_dash);
        }
    }

void HelfrichMeshForceCompute::communicateSigma()
    {
#ifdef ENABLE_MPI
    if (!m_comm)
        return;

    const unsigned int n_local = m_pdata->getN();
    const unsigned int n_tot = n_local + m_pdata->getNGhosts();

    if (m_sigma_comm.getNumElements() < n_tot)
        {
        GPUArray<Scalar4> tmp_sigma_comm(m_pdata->getMaxN(), m_exec_conf);
        m_sigma_comm.swap(tmp_sigma_comm);
        }

        {
        ArrayHandle<Scalar> h_sigma(m_sigma, access_location::host, access_mode::read);
        ArrayHandle<Scalar3> h_sigma_dash(m_sigma_dash, access_location::host, access_mode::read);
        ArrayHandle<Scalar4> h_sigma_comm(m_sigma_comm,
                                          access_location::host,
                                          access_mode::overwrite);

        for (unsigned int i = 0; i < n_local; i++)
            {
            h_sigma_comm.data[i] = make_scalar4(h_sigma_dash.data[i].x,
                                                h_sigma_dash.data[i].y,
                                                h_sigma_dash.data[i].z,
                                                h_sigma.data[i]);
            }
        }

    m_comm->updateGhostArray(m_sigma_comm);

        {
        ArrayHandle<Scalar> h_sigma(m_sigma, access_location::host, access_mode::readwrite);
        ArrayHandle<Scalar3> h_sigma_dash(m_sigma_dash,
                                          access_location::host,
                                          access_mode::readwrite);
        ArrayHandle<Scalar4> h_sigma_comm(m_sigma_comm, access_location::host, access_mode::read);

        for (unsigned int i = n_local; i < n_tot; i++)
            {
            h_sigma_dash.data[i] = make_scalar3(h_sigma_comm.data[i].x,
                                                h_sigma_comm.data[i].y,
                                                h_sigma_comm.data[i].z);
            h_sigma.data[i] = h_sigma_comm.data[i].w;
            }
        }
#endif
    }

/*! Actually perform the force computation
    \param timestep Current time step
 */
void HelfrichMeshForceCompute::computeForces(uint64_t timestep)
    {
    resizeSigmaArrays();
    precomputeParameter();
    communicateSigma();

    assert(m_pdata);
    // access the particle data arrays
    ArrayHandle<Scalar4> h_pos(m_pdata->getPositions(), access_location::host, access_mode::read);

    ArrayHandle<unsigned int> h_rtag(m_pdata->getRTags(), access_location::host, access_mode::read);

    ArrayHandle<Scalar4> h_force(m_force, access_location::host, access_mode::overwrite);
    ArrayHandle<Scalar> h_virial(m_virial, access_location::host, access_mode::overwrite);
    size_t virial_pitch = m_virial.getPitch();
    ArrayHandle<Scalar> h_params(m_params, access_location::host, access_mode::read);

    ArrayHandle<typename MeshBond::members_t> h_bonds(
        m_mesh_data->getMeshBondData()->getMembersArray(),
        access_location::host,
        access_mode::read);

    ArrayHandle<Scalar> h_sigma(m_sigma, access_location::host, access_mode::read);
    ArrayHandle<Scalar3> h_sigma_dash(m_sigma_dash, access_location::host, access_mode::read);

    assert(h_force.data);
    assert(h_virial.data);
    assert(h_pos.data);
    assert(h_rtag.data);
    assert(h_bonds.data);
    assert(h_sigma.data);
    assert(h_sigma_dash.data);

    m_force.zeroFill();
    m_virial.zeroFill();

    const BoxDim& box = m_pdata->getGlobalBox();

    PDataFlags flags = m_pdata->getFlags();
    bool compute_virial = flags[pdata_flag::pressure_tensor];

    Scalar helfrich_virial[6];
    for (unsigned int i = 0; i < 6; i++)
        helfrich_virial[i] = Scalar(0.0);

    const unsigned int size = (unsigned int)m_mesh_data->getMeshBondData()->getN();
    for (unsigned int i = 0; i < size; i++)
        {
        const typename MeshBond::members_t& bond = h_bonds.data[i];

        unsigned int btag_a = bond.tag[0];
        assert(btag_a < m_pdata->getMaximumTag() + 1);
        unsigned int btag_b = bond.tag[1];
        assert(btag_b < m_pdata->getMaximumTag() + 1);
        unsigned int btag_c = bond.tag[2];
        assert(btag_c < m_pdata->getMaximumTag() + 1);
        unsigned int btag_d = bond.tag[3];
        assert(btag_d < m_pdata->getMaximumTag() + 1);

        if (btag_c == btag_d)
            continue;

        unsigned int idx_a = h_rtag.data[btag_a];
        unsigned int idx_b = h_rtag.data[btag_b];
        unsigned int idx_c = h_rtag.data[btag_c];
        unsigned int idx_d = h_rtag.data[btag_d];

        assert(idx_a < m_pdata->getN() + m_pdata->getNGhosts());
        assert(idx_b < m_pdata->getN() + m_pdata->getNGhosts());
        assert(idx_c < m_pdata->getN() + m_pdata->getNGhosts());
        assert(idx_d < m_pdata->getN() + m_pdata->getNGhosts());

        Scalar3 dab;
        dab.x = h_pos.data[idx_a].x - h_pos.data[idx_b].x;
        dab.y = h_pos.data[idx_a].y - h_pos.data[idx_b].y;
        dab.z = h_pos.data[idx_a].z - h_pos.data[idx_b].z;

        Scalar3 dac;
        dac.x = h_pos.data[idx_a].x - h_pos.data[idx_c].x;
        dac.y = h_pos.data[idx_a].y - h_pos.data[idx_c].y;
        dac.z = h_pos.data[idx_a].z - h_pos.data[idx_c].z;

        Scalar3 dad;
        dad.x = h_pos.data[idx_a].x - h_pos.data[idx_d].x;
        dad.y = h_pos.data[idx_a].y - h_pos.data[idx_d].y;
        dad.z = h_pos.data[idx_a].z - h_pos.data[idx_d].z;

        Scalar3 dbc;
        dbc.x = h_pos.data[idx_b].x - h_pos.data[idx_c].x;
        dbc.y = h_pos.data[idx_b].y - h_pos.data[idx_c].y;
        dbc.z = h_pos.data[idx_b].z - h_pos.data[idx_c].z;

        Scalar3 dbd;
        dbd.x = h_pos.data[idx_b].x - h_pos.data[idx_d].x;
        dbd.y = h_pos.data[idx_b].y - h_pos.data[idx_d].y;
        dbd.z = h_pos.data[idx_b].z - h_pos.data[idx_d].z;

        dab = box.minImage(dab);
        dac = box.minImage(dac);
        dad = box.minImage(dad);
        dbc = box.minImage(dbc);
        dbd = box.minImage(dbd);

        Scalar rsqab = dab.x * dab.x + dab.y * dab.y + dab.z * dab.z;
        Scalar rab = sqrt(rsqab);
        Scalar rsqac = dac.x * dac.x + dac.y * dac.y + dac.z * dac.z;
        Scalar rac = sqrt(rsqac);
        Scalar rsqad = dad.x * dad.x + dad.y * dad.y + dad.z * dad.z;
        Scalar rad = sqrt(rsqad);

        Scalar rsqbc = dbc.x * dbc.x + dbc.y * dbc.y + dbc.z * dbc.z;
        Scalar rbc = sqrt(rsqbc);
        Scalar rsqbd = dbd.x * dbd.x + dbd.y * dbd.y + dbd.z * dbd.z;
        Scalar rbd = sqrt(rsqbd);

        Scalar3 nab, nac, nad, nbc, nbd;
        nab = dab / rab;
        nac = dac / rac;
        nad = dad / rad;
        nbc = dbc / rbc;
        nbd = dbd / rbd;

        Scalar c_accb = nac.x * nbc.x + nac.y * nbc.y + nac.z * nbc.z;
        if (c_accb > 1.0)
            c_accb = 1.0;
        if (c_accb < -1.0)
            c_accb = -1.0;

        Scalar c_addb = nad.x * nbd.x + nad.y * nbd.y + nad.z * nbd.z;
        if (c_addb > 1.0)
            c_addb = 1.0;
        if (c_addb < -1.0)
            c_addb = -1.0;

        Scalar c_abbc = -nab.x * nbc.x - nab.y * nbc.y - nab.z * nbc.z;
        if (c_abbc > 1.0)
            c_abbc = 1.0;
        if (c_abbc < -1.0)
            c_abbc = -1.0;

        Scalar c_abbd = -nab.x * nbd.x - nab.y * nbd.y - nab.z * nbd.z;
        if (c_abbd > 1.0)
            c_abbd = 1.0;
        if (c_abbd < -1.0)
            c_abbd = -1.0;

        Scalar c_baac = nab.x * nac.x + nab.y * nac.y + nab.z * nac.z;
        if (c_baac > 1.0)
            c_baac = 1.0;
        if (c_baac < -1.0)
            c_baac = -1.0;

        Scalar c_baad = nab.x * nad.x + nab.y * nad.y + nab.z * nad.z;
        if (c_baad > 1.0)
            c_baad = 1.0;
        if (c_baad < -1.0)
            c_baad = -1.0;

        Scalar inv_s_accb = sqrt(1.0 - c_accb * c_accb);
        if (inv_s_accb < SMALL)
            inv_s_accb = SMALL;
        inv_s_accb = 1.0 / inv_s_accb;

        Scalar inv_s_addb = sqrt(1.0 - c_addb * c_addb);
        if (inv_s_addb < SMALL)
            inv_s_addb = SMALL;
        inv_s_addb = 1.0 / inv_s_addb;

        Scalar inv_s_abbc = sqrt(1.0 - c_abbc * c_abbc);
        if (inv_s_abbc < SMALL)
            inv_s_abbc = SMALL;
        inv_s_abbc = 1.0 / inv_s_abbc;

        Scalar inv_s_abbd = sqrt(1.0 - c_abbd * c_abbd);
        if (inv_s_abbd < SMALL)
            inv_s_abbd = SMALL;
        inv_s_abbd = 1.0 / inv_s_abbd;

        Scalar inv_s_baac = sqrt(1.0 - c_baac * c_baac);
        if (inv_s_baac < SMALL)
            inv_s_baac = SMALL;
        inv_s_baac = 1.0 / inv_s_baac;

        Scalar inv_s_baad = sqrt(1.0 - c_baad * c_baad);
        if (inv_s_baad < SMALL)
            inv_s_baad = SMALL;
        inv_s_baad = 1.0 / inv_s_baad;

        Scalar cot_accb = c_accb * inv_s_accb;
        Scalar cot_addb = c_addb * inv_s_addb;

        Scalar sigma_hat_ab = (cot_accb + cot_addb) / 2;

        Scalar3 sigma_dash_a = h_sigma_dash.data[idx_a]; // precomputed
        Scalar3 sigma_dash_b = h_sigma_dash.data[idx_b]; // precomputed
        Scalar3 sigma_dash_c = h_sigma_dash.data[idx_c]; // precomputed
        Scalar3 sigma_dash_d = h_sigma_dash.data[idx_d]; // precomputed

        Scalar sigma_a = h_sigma.data[idx_a]; // precomputed
        Scalar sigma_b = h_sigma.data[idx_b]; // precomputed
        Scalar sigma_c = h_sigma.data[idx_c]; // precomputed
        Scalar sigma_d = h_sigma.data[idx_d]; // precomputed

        Scalar3 dc_abbc, dc_abbd, dc_baac, dc_baad;
        dc_abbc = -nbc / rab - c_abbc / rab * nab;
        dc_abbd = -nbd / rab - c_abbd / rab * nab;
        dc_baac = nac / rab - c_baac / rab * nab;
        dc_baad = nad / rab - c_baad / rab * nab;

        Scalar3 dsigma_hat_ac, dsigma_hat_ad, dsigma_hat_bc, dsigma_hat_bd;
        dsigma_hat_ac = inv_s_abbc * inv_s_abbc * inv_s_abbc * dc_abbc / 2;
        dsigma_hat_ad = inv_s_abbd * inv_s_abbd * inv_s_abbd * dc_abbd / 2;
        dsigma_hat_bc = inv_s_baac * inv_s_baac * inv_s_baac * dc_baac / 2;
        dsigma_hat_bd = inv_s_baad * inv_s_baad * inv_s_baad * dc_baad / 2;

        Scalar3 dsigma_a, dsigma_b, dsigma_c, dsigma_d;
        dsigma_a = (dsigma_hat_ac * rsqac + dsigma_hat_ad * rsqad + 2 * sigma_hat_ab * dab) / 4;
        dsigma_b = (dsigma_hat_bc * rsqbc + dsigma_hat_bd * rsqbd + 2 * sigma_hat_ab * dab) / 4;
        dsigma_c = (dsigma_hat_ac * rsqac + dsigma_hat_bc * rsqbc) / 4;
        dsigma_d = (dsigma_hat_ad * rsqad + dsigma_hat_bd * rsqbd) / 4;

        // sigma_dash . d(sigma_dash)/d(dab) for each vertex of the triangle pair. Since sigma_dash
        // is a vector, its derivative is a matrix. Multiplying it by sigma_dash gives
        // sigma_hat * sigma_dash plus (sigma_dash . d_xy) * grad(sigma_hat) for every weight that
        // depends on dab.
        Scalar3 g_a = sigma_hat_ab * sigma_dash_a + dot(sigma_dash_a, dac) * dsigma_hat_ac
                      + dot(sigma_dash_a, dad) * dsigma_hat_ad;
        Scalar3 g_b = -sigma_hat_ab * sigma_dash_b + dot(sigma_dash_b, dbc) * dsigma_hat_bc
                      + dot(sigma_dash_b, dbd) * dsigma_hat_bd;
        Scalar3 g_c
            = -dot(sigma_dash_c, dac) * dsigma_hat_ac - dot(sigma_dash_c, dbc) * dsigma_hat_bc;
        Scalar3 g_d
            = -dot(sigma_dash_d, dad) * dsigma_hat_ad - dot(sigma_dash_d, dbd) * dsigma_hat_bd;

        Scalar inv_sigma_a = 1.0 / sigma_a;
        Scalar inv_sigma_b = 1.0 / sigma_b;
        Scalar inv_sigma_c = 1.0 / sigma_c;
        Scalar inv_sigma_d = 1.0 / sigma_d;

        Scalar sigma_dash_a2 = 0.5 * dot(sigma_dash_a, sigma_dash_a) * inv_sigma_a * inv_sigma_a;
        Scalar sigma_dash_b2 = 0.5 * dot(sigma_dash_b, sigma_dash_b) * inv_sigma_b * inv_sigma_b;
        Scalar sigma_dash_c2 = 0.5 * dot(sigma_dash_c, sigma_dash_c) * inv_sigma_c * inv_sigma_c;
        Scalar sigma_dash_d2 = 0.5 * dot(sigma_dash_d, sigma_dash_d) * inv_sigma_d * inv_sigma_d;

        Scalar3 Fa = -(g_a * inv_sigma_a - sigma_dash_a2 * dsigma_a)
                     - (g_b * inv_sigma_b - sigma_dash_b2 * dsigma_b)
                     - (g_c * inv_sigma_c - sigma_dash_c2 * dsigma_c)
                     - (g_d * inv_sigma_d - sigma_dash_d2 * dsigma_d);

        unsigned int meshbond_type = m_mesh_data->getMeshBondData()->getTypeByIndex(i);

        Fa *= h_params.data[meshbond_type];
        if (compute_virial)
            {
            helfrich_virial[0] = Scalar(1. / 2.) * dab.x * Fa.x; // xx
            helfrich_virial[1] = Scalar(1. / 2.) * dab.y * Fa.x; // xy
            helfrich_virial[2] = Scalar(1. / 2.) * dab.z * Fa.x; // xz
            helfrich_virial[3] = Scalar(1. / 2.) * dab.y * Fa.y; // yy
            helfrich_virial[4] = Scalar(1. / 2.) * dab.z * Fa.y; // yz
            helfrich_virial[5] = Scalar(1. / 2.) * dab.z * Fa.z; // zz
            }

        // Now, apply the force to each individual atom a,b,c, and accumulate the energy/virial
        // do not update ghost particles
        if (idx_a < m_pdata->getN())
            {
            h_force.data[idx_a].x += Fa.x;
            h_force.data[idx_a].y += Fa.y;
            h_force.data[idx_a].z += Fa.z;
            h_force.data[idx_a].w = h_params.data[meshbond_type] * 0.5
                                    * dot(sigma_dash_a, sigma_dash_a) * inv_sigma_a;
            for (int j = 0; j < 6; j++)
                h_virial.data[j * virial_pitch + idx_a] += helfrich_virial[j];
            }

        if (idx_b < m_pdata->getN())
            {
            h_force.data[idx_b].x -= Fa.x;
            h_force.data[idx_b].y -= Fa.y;
            h_force.data[idx_b].z -= Fa.z;
            h_force.data[idx_b].w = h_params.data[meshbond_type] * 0.5
                                    * dot(sigma_dash_b, sigma_dash_b) * inv_sigma_b;
            for (int j = 0; j < 6; j++)
                h_virial.data[j * virial_pitch + idx_b] += helfrich_virial[j];
            }
        }
    }

void HelfrichMeshForceCompute::precomputeParameter()
    {
    ArrayHandle<Scalar4> h_pos(m_pdata->getPositions(), access_location::host, access_mode::read);

    ArrayHandle<unsigned int> h_rtag(m_pdata->getRTags(), access_location::host, access_mode::read);

    ArrayHandle<typename MeshBond::members_t> h_bonds(
        m_mesh_data->getMeshBondData()->getMembersArray(),
        access_location::host,
        access_mode::read);

    const BoxDim& box = m_pdata->getGlobalBox();

    ArrayHandle<Scalar> h_sigma(m_sigma, access_location::host, access_mode::overwrite);
    ArrayHandle<Scalar3> h_sigma_dash(m_sigma_dash, access_location::host, access_mode::overwrite);

    m_sigma.zeroFill();
    m_sigma_dash.zeroFill();

    const unsigned int size = (unsigned int)m_mesh_data->getMeshBondData()->getN();
    for (unsigned int i = 0; i < size; i++)
        {
        const typename MeshBond::members_t& bond = h_bonds.data[i];

        unsigned int btag_a = bond.tag[0];
        assert(btag_a < m_pdata->getMaximumTag() + 1);
        unsigned int btag_b = bond.tag[1];
        assert(btag_b < m_pdata->getMaximumTag() + 1);
        unsigned int btag_c = bond.tag[2];
        assert(btag_c < m_pdata->getMaximumTag() + 1);
        unsigned int btag_d = bond.tag[3];
        assert(btag_d < m_pdata->getMaximumTag() + 1);

        if (btag_c == btag_d)
            continue;

        unsigned int idx_a = h_rtag.data[btag_a];
        unsigned int idx_b = h_rtag.data[btag_b];
        unsigned int idx_c = h_rtag.data[btag_c];
        unsigned int idx_d = h_rtag.data[btag_d];

        assert(idx_a < m_pdata->getN() + m_pdata->getNGhosts());
        assert(idx_b < m_pdata->getN() + m_pdata->getNGhosts());
        assert(idx_c < m_pdata->getN() + m_pdata->getNGhosts());
        assert(idx_d < m_pdata->getN() + m_pdata->getNGhosts());

        Scalar3 dab;
        dab.x = h_pos.data[idx_a].x - h_pos.data[idx_b].x;
        dab.y = h_pos.data[idx_a].y - h_pos.data[idx_b].y;
        dab.z = h_pos.data[idx_a].z - h_pos.data[idx_b].z;

        Scalar3 dac;
        dac.x = h_pos.data[idx_a].x - h_pos.data[idx_c].x;
        dac.y = h_pos.data[idx_a].y - h_pos.data[idx_c].y;
        dac.z = h_pos.data[idx_a].z - h_pos.data[idx_c].z;

        Scalar3 dad;
        dad.x = h_pos.data[idx_a].x - h_pos.data[idx_d].x;
        dad.y = h_pos.data[idx_a].y - h_pos.data[idx_d].y;
        dad.z = h_pos.data[idx_a].z - h_pos.data[idx_d].z;

        Scalar3 dbc;
        dbc.x = h_pos.data[idx_b].x - h_pos.data[idx_c].x;
        dbc.y = h_pos.data[idx_b].y - h_pos.data[idx_c].y;
        dbc.z = h_pos.data[idx_b].z - h_pos.data[idx_c].z;

        Scalar3 dbd;
        dbd.x = h_pos.data[idx_b].x - h_pos.data[idx_d].x;
        dbd.y = h_pos.data[idx_b].y - h_pos.data[idx_d].y;
        dbd.z = h_pos.data[idx_b].z - h_pos.data[idx_d].z;

        dab = box.minImage(dab);
        dac = box.minImage(dac);
        dad = box.minImage(dad);
        dbc = box.minImage(dbc);
        dbd = box.minImage(dbd);

        Scalar rsqab = dab.x * dab.x + dab.y * dab.y + dab.z * dab.z;
        Scalar rab = sqrt(rsqab);
        Scalar rac = dac.x * dac.x + dac.y * dac.y + dac.z * dac.z;
        rac = sqrt(rac);
        Scalar rad = dad.x * dad.x + dad.y * dad.y + dad.z * dad.z;
        rad = sqrt(rad);

        Scalar rbc = dbc.x * dbc.x + dbc.y * dbc.y + dbc.z * dbc.z;
        rbc = sqrt(rbc);
        Scalar rbd = dbd.x * dbd.x + dbd.y * dbd.y + dbd.z * dbd.z;
        rbd = sqrt(rbd);

        Scalar3 nab, nac, nad, nbc, nbd;
        nab = dab / rab;
        nac = dac / rac;
        nad = dad / rad;
        nbc = dbc / rbc;
        nbd = dbd / rbd;

        Scalar c_accb = nac.x * nbc.x + nac.y * nbc.y + nac.z * nbc.z;
        if (c_accb > 1.0)
            c_accb = 1.0;
        if (c_accb < -1.0)
            c_accb = -1.0;

        Scalar c_addb = nad.x * nbd.x + nad.y * nbd.y + nad.z * nbd.z;
        if (c_addb > 1.0)
            c_addb = 1.0;
        if (c_addb < -1.0)
            c_addb = -1.0;

        Scalar inv_s_accb = sqrt(1.0 - c_accb * c_accb);
        if (inv_s_accb < SMALL)
            inv_s_accb = SMALL;
        inv_s_accb = 1.0 / inv_s_accb;

        Scalar inv_s_addb = sqrt(1.0 - c_addb * c_addb);
        if (inv_s_addb < SMALL)
            inv_s_addb = SMALL;
        inv_s_addb = 1.0 / inv_s_addb;

        Scalar cot_accb = c_accb * inv_s_accb;
        Scalar cot_addb = c_addb * inv_s_addb;

        Scalar sigma_hat_ab = (cot_accb + cot_addb) / 2;

        Scalar sigma_a = sigma_hat_ab * rsqab * 0.25;

        if (idx_a < m_pdata->getN())
            {
            h_sigma.data[idx_a] += sigma_a;
            h_sigma_dash.data[idx_a].x += sigma_hat_ab * dab.x;
            h_sigma_dash.data[idx_a].y += sigma_hat_ab * dab.y;
            h_sigma_dash.data[idx_a].z += sigma_hat_ab * dab.z;
            }

        if (idx_b < m_pdata->getN())
            {
            h_sigma.data[idx_b] += sigma_a;
            h_sigma_dash.data[idx_b].x -= sigma_hat_ab * dab.x;
            h_sigma_dash.data[idx_b].y -= sigma_hat_ab * dab.y;
            h_sigma_dash.data[idx_b].z -= sigma_hat_ab * dab.z;
            }
        }
    }

Scalar HelfrichMeshForceCompute::energyDiff(unsigned int idx_a,
                                            unsigned int idx_b,
                                            unsigned int idx_c,
                                            unsigned int idx_d,
                                            unsigned int type_id)
    {
    ArrayHandle<Scalar4> h_pos(m_pdata->getPositions(), access_location::host, access_mode::read);

    ArrayHandle<Scalar> h_sigma(m_sigma, access_location::host, access_mode::read);
    ArrayHandle<Scalar3> h_sigma_dash(m_sigma_dash, access_location::host, access_mode::read);

    ArrayHandle<Scalar> h_params(m_params, access_location::host, access_mode::read);

    const BoxDim& box = m_pdata->getGlobalBox();

    // calculate d\vec{r}
    Scalar3 dab;
    dab.x = h_pos.data[idx_a].x - h_pos.data[idx_b].x;
    dab.y = h_pos.data[idx_a].y - h_pos.data[idx_b].y;
    dab.z = h_pos.data[idx_a].z - h_pos.data[idx_b].z;

    Scalar3 dac;
    dac.x = h_pos.data[idx_a].x - h_pos.data[idx_c].x;
    dac.y = h_pos.data[idx_a].y - h_pos.data[idx_c].y;
    dac.z = h_pos.data[idx_a].z - h_pos.data[idx_c].z;

    Scalar3 dad;
    dad.x = h_pos.data[idx_a].x - h_pos.data[idx_d].x;
    dad.y = h_pos.data[idx_a].y - h_pos.data[idx_d].y;
    dad.z = h_pos.data[idx_a].z - h_pos.data[idx_d].z;

    Scalar3 dbc;
    dbc.x = h_pos.data[idx_b].x - h_pos.data[idx_c].x;
    dbc.y = h_pos.data[idx_b].y - h_pos.data[idx_c].y;
    dbc.z = h_pos.data[idx_b].z - h_pos.data[idx_c].z;

    Scalar3 dbd;
    dbd.x = h_pos.data[idx_b].x - h_pos.data[idx_d].x;
    dbd.y = h_pos.data[idx_b].y - h_pos.data[idx_d].y;
    dbd.z = h_pos.data[idx_b].z - h_pos.data[idx_d].z;

    Scalar3 dcd;
    dcd.x = h_pos.data[idx_c].x - h_pos.data[idx_d].x;
    dcd.y = h_pos.data[idx_c].y - h_pos.data[idx_d].y;
    dcd.z = h_pos.data[idx_c].z - h_pos.data[idx_d].z;

    // apply minimum image conventions to all 3 vectors
    dab = box.minImage(dab);
    dac = box.minImage(dac);
    dad = box.minImage(dad);
    dbc = box.minImage(dbc);
    dbd = box.minImage(dbd);
    dcd = box.minImage(dcd);

    Scalar rsqab = dab.x * dab.x + dab.y * dab.y + dab.z * dab.z;
    Scalar rab = sqrt(rsqab);
    Scalar rsqac = dac.x * dac.x + dac.y * dac.y + dac.z * dac.z;
    Scalar rac = sqrt(rsqac);
    Scalar rsqad = dad.x * dad.x + dad.y * dad.y + dad.z * dad.z;
    Scalar rad = sqrt(rsqad);

    Scalar rsqbc = dbc.x * dbc.x + dbc.y * dbc.y + dbc.z * dbc.z;
    Scalar rbc = sqrt(rsqbc);
    Scalar rsqbd = dbd.x * dbd.x + dbd.y * dbd.y + dbd.z * dbd.z;
    Scalar rbd = sqrt(rsqbd);
    Scalar rsqcd = dcd.x * dcd.x + dcd.y * dcd.y + dcd.z * dcd.z;
    Scalar rcd = sqrt(rsqcd);

    Scalar3 nab, nac, nad, nbc, nbd, ncd;
    nab = dab / rab;
    nac = dac / rac;
    nad = dad / rad;
    nbc = dbc / rbc;
    nbd = dbd / rbd;
    ncd = dcd / rcd;

    Scalar c_accb = nac.x * nbc.x + nac.y * nbc.y + nac.z * nbc.z;
    if (c_accb > 1.0)
        c_accb = 1.0;
    if (c_accb < -1.0)
        c_accb = -1.0;

    Scalar inv_s_accb = sqrt(1.0 - c_accb * c_accb);
    if (inv_s_accb < SMALL)
        inv_s_accb = SMALL;
    inv_s_accb = 1.0 / inv_s_accb;

    Scalar c_addb = nad.x * nbd.x + nad.y * nbd.y + nad.z * nbd.z;
    if (c_addb > 1.0)
        c_addb = 1.0;
    if (c_addb < -1.0)
        c_addb = -1.0;

    Scalar inv_s_addb = sqrt(1.0 - c_addb * c_addb);
    if (inv_s_addb < SMALL)
        inv_s_addb = SMALL;
    inv_s_addb = 1.0 / inv_s_addb;

    Scalar c_abbc = -(nab.x * nbc.x + nab.y * nbc.y + nab.z * nbc.z);
    if (c_abbc > 1.0)
        c_abbc = 1.0;
    if (c_abbc < -1.0)
        c_abbc = -1.0;

    Scalar inv_s_abbc = sqrt(1.0 - c_abbc * c_abbc);
    if (inv_s_abbc < SMALL)
        inv_s_abbc = SMALL;
    inv_s_abbc = 1.0 / inv_s_abbc;

    Scalar c_abbd = -(nab.x * nbd.x + nab.y * nbd.y + nab.z * nbd.z);
    if (c_abbd > 1.0)
        c_abbd = 1.0;
    if (c_abbd < -1.0)
        c_abbd = -1.0;

    Scalar inv_s_abbd = sqrt(1.0 - c_abbd * c_abbd);
    if (inv_s_abbd < SMALL)
        inv_s_abbd = SMALL;
    inv_s_abbd = 1.0 / inv_s_abbd;

    Scalar c_baac = nab.x * nac.x + nab.y * nac.y + nab.z * nac.z;
    if (c_baac > 1.0)
        c_baac = 1.0;
    if (c_baac < -1.0)
        c_baac = -1.0;

    Scalar inv_s_baac = sqrt(1.0 - c_baac * c_baac);
    if (inv_s_baac < SMALL)
        inv_s_baac = SMALL;
    inv_s_baac = 1.0 / inv_s_baac;

    Scalar c_baad = nab.x * nad.x + nab.y * nad.y + nab.z * nad.z;
    if (c_baad > 1.0)
        c_baad = 1.0;
    if (c_baad < -1.0)
        c_baad = -1.0;

    Scalar inv_s_baad = sqrt(1.0 - c_baad * c_baad);
    if (inv_s_baad < SMALL)
        inv_s_baad = SMALL;
    inv_s_baad = 1.0 / inv_s_baad;

    Scalar c_caad = nac.x * nad.x + nac.y * nad.y + nac.z * nad.z;
    if (c_caad > 1.0)
        c_caad = 1.0;
    if (c_caad < -1.0)
        c_caad = -1.0;

    Scalar inv_s_caad = sqrt(1.0 - c_caad * c_caad);
    if (inv_s_caad < SMALL)
        inv_s_caad = SMALL;
    inv_s_caad = 1.0 / inv_s_caad;

    Scalar c_cbbd = nbc.x * nbd.x + nbc.y * nbd.y + nbc.z * nbd.z;
    if (c_cbbd > 1.0)
        c_cbbd = 1.0;
    if (c_cbbd < -1.0)
        c_cbbd = -1.0;

    Scalar inv_s_cbbd = sqrt(1.0 - c_cbbd * c_cbbd);
    if (inv_s_cbbd < SMALL)
        inv_s_cbbd = SMALL;
    inv_s_cbbd = 1.0 / inv_s_cbbd;

    Scalar c_accd = -(nac.x * ncd.x + nac.y * ncd.y + nac.z * ncd.z);
    if (c_accd > 1.0)
        c_accd = 1.0;
    if (c_accd < -1.0)
        c_accd = -1.0;

    Scalar inv_s_accd = sqrt(1.0 - c_accd * c_accd);
    if (inv_s_accd < SMALL)
        inv_s_accd = SMALL;
    inv_s_accd = 1.0 / inv_s_accd;

    Scalar c_addc = nad.x * ncd.x + nad.y * ncd.y + nad.z * ncd.z;
    if (c_addc > 1.0)
        c_addc = 1.0;
    if (c_addc < -1.0)
        c_addc = -1.0;

    Scalar inv_s_addc = sqrt(1.0 - c_addc * c_addc);
    if (inv_s_addc < SMALL)
        inv_s_addc = SMALL;
    inv_s_addc = 1.0 / inv_s_addc;

    Scalar c_bccd = -(nbc.x * ncd.x + nbc.y * ncd.y + nbc.z * ncd.z);
    if (c_bccd > 1.0)
        c_bccd = 1.0;
    if (c_bccd < -1.0)
        c_bccd = -1.0;

    Scalar inv_s_bccd = sqrt(1.0 - c_bccd * c_bccd);
    if (inv_s_bccd < SMALL)
        inv_s_bccd = SMALL;
    inv_s_bccd = 1.0 / inv_s_bccd;

    Scalar c_bddc = nbd.x * ncd.x + nbd.y * ncd.y + nbd.z * ncd.z;
    if (c_bddc > 1.0)
        c_bddc = 1.0;
    if (c_bddc < -1.0)
        c_bddc = -1.0;

    Scalar inv_s_bddc = sqrt(1.0 - c_bddc * c_bddc);
    if (inv_s_bddc < SMALL)
        inv_s_bddc = SMALL;
    inv_s_bddc = 1.0 / inv_s_bddc;

    Scalar cot_accb = c_accb * inv_s_accb;
    Scalar cot_addb = c_addb * inv_s_addb;
    Scalar cot_baac = c_baac * inv_s_baac;
    Scalar cot_baad = c_baad * inv_s_baad;
    Scalar cot_abbc = c_abbc * inv_s_abbc;
    Scalar cot_abbd = c_abbd * inv_s_abbd;

    Scalar cot_caad = c_caad * inv_s_caad;
    Scalar cot_cbbd = c_cbbd * inv_s_cbbd;
    Scalar cot_accd = c_accd * inv_s_accd;
    Scalar cot_addc = c_addc * inv_s_addc;
    Scalar cot_bccd = c_bccd * inv_s_bccd;
    Scalar cot_bddc = c_bddc * inv_s_bddc;

    Scalar sigma_hat_ab = -(cot_accb + cot_addb) * 0.5;
    Scalar sigma_hat_cd = (cot_caad + cot_cbbd) * 0.5;
    Scalar sigma_hat_ac = (cot_addc - cot_abbc) * 0.5;
    Scalar sigma_hat_ad = (cot_accd - cot_abbd) * 0.5;
    Scalar sigma_hat_bc = (cot_bddc - cot_baac) * 0.5;
    Scalar sigma_hat_bd = (cot_bccd - cot_baad) * 0.5;

    Scalar sigma_a = h_sigma.data[idx_a]; // precomputed
    Scalar sigma_b = h_sigma.data[idx_b]; // precomputed
    Scalar sigma_c = h_sigma.data[idx_c]; // precomputed
    Scalar sigma_d = h_sigma.data[idx_d]; // precomputed

    m_sigma_diff_a = (sigma_hat_ab * rsqab + sigma_hat_ac * rsqac + sigma_hat_ad * rsqad) * 0.25;
    m_sigma_diff_b = (sigma_hat_ab * rsqab + sigma_hat_bc * rsqbc + sigma_hat_bd * rsqbd) * 0.25;
    m_sigma_diff_c = (sigma_hat_ac * rsqac + sigma_hat_bc * rsqbc + sigma_hat_cd * rsqcd) * 0.25;
    m_sigma_diff_d = (sigma_hat_ad * rsqad + sigma_hat_bd * rsqbd + sigma_hat_cd * rsqcd) * 0.25;

    Scalar sigma_a_n = sigma_a + m_sigma_diff_a;
    Scalar sigma_b_n = sigma_b + m_sigma_diff_b;
    Scalar sigma_c_n = sigma_c + m_sigma_diff_c;
    Scalar sigma_d_n = sigma_d + m_sigma_diff_d;

    Scalar3 sigma_dash_a = h_sigma_dash.data[idx_a]; // precomputed
    Scalar3 sigma_dash_b = h_sigma_dash.data[idx_b]; // precomputed
    Scalar3 sigma_dash_c = h_sigma_dash.data[idx_c]; // precomputed
    Scalar3 sigma_dash_d = h_sigma_dash.data[idx_d]; // precomputed

    m_sigma_dash_diff_a = sigma_hat_ab * dab + sigma_hat_ac * dac + sigma_hat_ad * dad;
    m_sigma_dash_diff_b = -sigma_hat_ab * dab + sigma_hat_bc * dbc + sigma_hat_bd * dbd;
    m_sigma_dash_diff_c = -sigma_hat_ac * dac - sigma_hat_bc * dbc + sigma_hat_cd * dcd;
    m_sigma_dash_diff_d = -sigma_hat_ad * dad - sigma_hat_bd * dbd - sigma_hat_cd * dcd;

    Scalar3 sigma_dash_a_n = sigma_dash_a + m_sigma_dash_diff_a;
    Scalar3 sigma_dash_b_n = sigma_dash_b + m_sigma_dash_diff_b;
    Scalar3 sigma_dash_c_n = sigma_dash_c + m_sigma_dash_diff_c;
    Scalar3 sigma_dash_d_n = sigma_dash_d + m_sigma_dash_diff_d;

    Scalar energy_old = dot(sigma_dash_a, sigma_dash_a) / sigma_a;
    energy_old += (dot(sigma_dash_b, sigma_dash_b) / sigma_b);
    energy_old += (dot(sigma_dash_c, sigma_dash_c) / sigma_c);
    energy_old += (dot(sigma_dash_d, sigma_dash_d) / sigma_d);

    Scalar energy_new = dot(sigma_dash_a_n, sigma_dash_a_n) / sigma_a_n;
    energy_new += (dot(sigma_dash_b_n, sigma_dash_b_n) / sigma_b_n);
    energy_new += (dot(sigma_dash_c_n, sigma_dash_c_n) / sigma_c_n);
    energy_new += (dot(sigma_dash_d_n, sigma_dash_d_n) / sigma_d_n);

    if (energy_new < 0)
        return DBL_MAX;

    return h_params.data[type_id] * 0.5 * (energy_new - energy_old);
    }

void HelfrichMeshForceCompute::postcomputeParameter(unsigned int idx_a,
                                                    unsigned int idx_b,
                                                    unsigned int idx_c,
                                                    unsigned int idx_d,
                                                    unsigned int type_id)
    {
    ArrayHandle<Scalar> h_sigma(m_sigma, access_location::host, access_mode::readwrite);
    ArrayHandle<Scalar3> h_sigma_dash(m_sigma_dash, access_location::host, access_mode::readwrite);

    h_sigma.data[idx_a] += m_sigma_diff_a;
    h_sigma.data[idx_b] += m_sigma_diff_b;
    h_sigma.data[idx_c] += m_sigma_diff_c;
    h_sigma.data[idx_d] += m_sigma_diff_d;

    h_sigma_dash.data[idx_a] += m_sigma_dash_diff_a;
    h_sigma_dash.data[idx_b] += m_sigma_dash_diff_b;
    h_sigma_dash.data[idx_c] += m_sigma_dash_diff_c;
    h_sigma_dash.data[idx_d] += m_sigma_dash_diff_d;
    }

namespace detail
    {
void export_HelfrichMeshForceCompute(pybind11::module& m)
    {
    pybind11::class_<HelfrichMeshForceCompute,
                     MeshForceCompute,
                     std::shared_ptr<HelfrichMeshForceCompute>>(m, "HelfrichMeshForceCompute")
        .def(pybind11::init<std::shared_ptr<SystemDefinition>, std::shared_ptr<MeshDefinition>>())
        .def("setParams", &HelfrichMeshForceCompute::setParamsPython)
        .def("getParams", &HelfrichMeshForceCompute::getParams);
    }

    } // end namespace detail
    } // end namespace md
    } // end namespace hoomd
