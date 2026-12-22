// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

/*! \file MeshDynamicBondUpdater.cc
    \brief Defines the MeshDynamicBondUpdater class
*/

#include "MeshDynamicBondUpdater.h"
#include "hoomd/RNGIdentifiers.h"
#include "hoomd/RandomNumbers.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <unordered_map>

#include <pybind11/stl_bind.h>
PYBIND11_MAKE_OPAQUE(std::vector<std::shared_ptr<hoomd::md::MeshForceCompute>>);

using namespace std;

namespace hoomd
    {
namespace md
    {
/*! \param sysdef System definition
 *  \param rotational_diffusion The diffusion across time
 *  \param group the particles to diffusion rotation on
 */

MeshDynamicBondUpdater::MeshDynamicBondUpdater(std::shared_ptr<SystemDefinition> sysdef,
                                               std::shared_ptr<Trigger> trigger,
                                               std::shared_ptr<MeshDefinition> mesh,
                                               unsigned int rounds_per_bond,
                                               Scalar selection_fraction,
                                               Scalar T)
    : Updater(sysdef, trigger), m_mesh(mesh), m_rounds_per_bond(rounds_per_bond),
      m_selection_fraction(selection_fraction), m_inv_kT(1.0 / T)
    {
    assert(m_pdata);
    assert(m_mesh);

    m_mesh->createMeshNeighborhood();

    m_exec_conf->msg->notice(5) << "Constructing MeshDynamicBondUpdater" << endl;
    }

MeshDynamicBondUpdater::~MeshDynamicBondUpdater()
    {
    m_exec_conf->msg->notice(5) << "Destroying MeshDynamicBondUpdater" << endl;
    }

/** Perform the needed calculations to update particle orientations
    \param timestep Current time step of the simulation
*/
void MeshDynamicBondUpdater::update(uint64_t timestep)
    {
    const unsigned int size = m_mesh->getMeshBondData()->getN();
    if (size == 0)
        return;

    uint16_t seed = m_sysdef->getSeed();

    for (auto& force : m_forces)
        force->precomputeParameter();

    const Index2D& table_indexer = m_mesh->getMeshBondData()->getGPUTableIndexer();

    ArrayHandle<typename MeshBond::members_t> h_meshbondlist(
        m_mesh->getMeshBondData()->getGPUTable(),
        access_location::host,
        access_mode::read);

    ArrayHandle<unsigned int> h_n_meshbond(m_mesh->getMeshBondData()->getNGroupsArray(),
                                           access_location::host,
                                           access_mode::read);

    ArrayHandle<unsigned int> h_meshbond_pos_list(m_mesh->getMeshBondData()->getGPUPosTable(),
                                                  access_location::host,
                                                  access_mode::read);

    ArrayHandle<typename MeshBond::members_t> h_bonds(m_mesh->getMeshBondData()->getMembersArray(),
                                                      access_location::host,
                                                      access_mode::readwrite);

    ArrayHandle<uint2> h_neigh_bonds(m_mesh->getNeighToBond(),
                                     access_location::host,
                                     access_mode::readwrite);

    ArrayHandle<typename Angle::members_t> h_triangles(
        m_mesh->getMeshTriangleData()->getMembersArray(),
        access_location::host,
        access_mode::readwrite);

    ArrayHandle<uint3> h_neigh_triags(m_mesh->getNeighToTriag(),
                                      access_location::host,
                                      access_mode::readwrite);

    ArrayHandle<unsigned int> h_rtag(m_pdata->getRTags(), access_location::host, access_mode::read);

    ArrayHandle<typeval_t> h_typeval(m_mesh->getMeshBondData()->getTypeValArray(),
                                     access_location::host,
                                     access_mode::read);

    const unsigned int n_select
        = std::max(1u, static_cast<unsigned int>(m_selection_fraction * size));
    const unsigned int n_rounds = m_rounds_per_bond * size / n_select;

    std::vector<unsigned int> selected;
    std::vector<unsigned int> claims(m_pdata->getMaximumTag() + 1, 0);
    std::unordered_map<uint64_t, int> bond_change;

    for (unsigned int round = 0; round < n_rounds; round++)
        {
        hoomd::RandomGenerator select_rng(
            hoomd::Seed(hoomd::RNGIdentifier::MeshDynamicBondUpdateOrder, timestep, seed),
            hoomd::Counter(m_exec_conf->getRank(), round));
        hoomd::UniformIntDistribution select_dist(size - 1);
        selected.resize(n_select);

        for (unsigned int k = 0; k < n_select; k++)
            selected[k] = select_dist(select_rng);

        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()), selected.end());

        for (unsigned int s = 0; s < selected.size(); s++)
            {
            unsigned int i = selected[s];
            const typename MeshBond::members_t& bond = h_bonds.data[i];
            for (unsigned int k = 0; k < 4; k++)
                claims[bond.tag[k]]++;
            }

        for (unsigned int s = 0; s < selected.size(); s++)
            {
            unsigned int i = selected[s];

            typename MeshBond::members_t& bond = h_bonds.data[i];
            assert(bond.tag[0] < m_pdata->getMaximumTag() + 1);
            assert(bond.tag[1] < m_pdata->getMaximumTag() + 1);

            bool independent = bond.tag[2] != bond.tag[3];
            for (unsigned int k = 0; k < 4 && independent; k++)
                {
                if (claims[bond.tag[k]] != 1)
                    independent = false;
                }
            if (!independent)
                continue;

            unsigned int tag_c = bond.tag[2];
            unsigned int tag_d = bond.tag[3];

            unsigned int idx_c = h_rtag.data[tag_c];
            unsigned int idx_d = h_rtag.data[tag_d];

                {
                ArrayHandle<Scalar4> h_pos(m_pdata->getPositions(),
                                           access_location::host,
                                           access_mode::read);
                Scalar3 boxL = m_pdata->getGlobalBox().getL() / 4;

                Scalar3 dcd;
                dcd.x = h_pos.data[idx_c].x - h_pos.data[idx_d].x;
                if (dcd.x > boxL.x || dcd.x < -boxL.x)
                    continue;
                dcd.y = h_pos.data[idx_c].y - h_pos.data[idx_d].y;
                if (dcd.y > boxL.y || dcd.y < -boxL.y)
                    continue;
                dcd.z = h_pos.data[idx_c].z - h_pos.data[idx_d].z;
                if (dcd.z > boxL.z || dcd.z < -boxL.z)
                    continue;
                }

            unsigned int tag_a = bond.tag[0];
            unsigned int tag_b = bond.tag[1];

            unsigned int idx_a = h_rtag.data[tag_a];
            unsigned int idx_b = h_rtag.data[tag_b];

            unsigned int test_idx = idx_c;

            for (unsigned int ii = 0; ii < h_n_meshbond.data[idx_c]; ii++)
                {
                if (h_meshbond_pos_list.data[table_indexer(idx_c, ii)] > 1)
                    continue;
                test_idx = h_meshbondlist.data[table_indexer(idx_c, ii)].idx[0];
                if (test_idx == idx_d)
                    break;
                }

            int n_bonds_cd = 0;
            if (test_idx == idx_d)
                n_bonds_cd = 1;

            auto change_it = bond_change.find(getBondPairKey(tag_c, tag_d));
            if (change_it != bond_change.end())
                n_bonds_cd += change_it->second;

            if (n_bonds_cd > 0)
                continue;

            unsigned int tr_idx1 = h_neigh_bonds.data[i].x;
            unsigned int tr_idx2 = h_neigh_bonds.data[i].y;

            typename Angle::members_t& triangleT = h_triangles.data[tr_idx1];

            for (unsigned int j = 0; j < 3; j++)
                {
                if (triangleT.tag[j] == tag_d)
                    {
                    tr_idx1 = h_neigh_bonds.data[i].y;
                    tr_idx2 = h_neigh_bonds.data[i].x;
                    break;
                    }
                }

            unsigned int type_id = h_typeval.data[i].type;

            Scalar energyDifference = 0;

            bool have_to_check_surrounding = false;
            for (auto& force : m_forces)
                {
                energyDifference += force->energyDiff(idx_a, idx_b, idx_c, idx_d, type_id);
                if (force->checkSurrounding())
                    have_to_check_surrounding = true;
                }

            // Initialize the RNG
            RandomGenerator rng(hoomd::Seed(RNGIdentifier::MeshDynamicBondUpdater, timestep, seed),
                                hoomd::Counter(i, round));

            // compute the random force
            UniformDistribution<Scalar> uniform(0, Scalar(1));

            Scalar rand_number = uniform(rng);
            Scalar part_func = exp(-m_inv_kT * energyDifference);

            std::vector<unsigned int> tr_idx(6);
            std::vector<unsigned int> b_idx(4);
            std::vector<unsigned int> v_idx(8);

            if (have_to_check_surrounding || part_func > rand_number)
                {
                v_idx[0] = tag_a;
                v_idx[1] = tag_b;

                tr_idx[0] = tr_idx1;
                tr_idx[1] = tr_idx2;
                v_idx[2] = tag_c;
                v_idx[3] = tag_d;

                unsigned int counter = 4;

                bool check_tic = true;

                for (unsigned int j = 0; j < 2 && check_tic; ++j)
                    {
                    unsigned int bic = h_neigh_triags.data[tr_idx[j]].x;
                    unsigned int bic2 = h_neigh_triags.data[tr_idx[j]].y;
                    if (bic == i)
                        {
                        bic = bic2;
                        bic2 = h_neigh_triags.data[tr_idx[j]].z;
                        }
                    else
                        {
                        if (bic2 == i)
                            bic2 = h_neigh_triags.data[tr_idx[j]].z;
                        }
                    if (h_bonds.data[bic].tag[0] == tag_a || h_bonds.data[bic].tag[1] == tag_a)
                        {
                        b_idx[2 * j] = bic;
                        b_idx[2 * j + 1] = bic2;
                        }
                    else
                        {
                        b_idx[2 * j + 1] = bic;
                        b_idx[2 * j] = bic2;
                        }
                    for (unsigned int k = 0; k < 2 && check_tic; ++k)
                        {
                        unsigned int tic = h_neigh_bonds.data[b_idx[2 * j + k]].x;
                        if (tic == tr_idx[j])
                            tic = h_neigh_bonds.data[b_idx[2 * j + k]].y;

                        for (unsigned int kk = 2; kk < counter - 2 && check_tic; kk++)
                            {
                            if (tic == tr_idx[kk])
                                check_tic = false;
                            }

                        if (check_tic)
                            {
                            unsigned int zaehler = 1;
                            unsigned int nv_idx = h_triangles.data[tic].tag[0];
                            while (nv_idx == v_idx[k] || nv_idx == v_idx[2 + j])
                                {
                                nv_idx = h_triangles.data[tic].tag[zaehler];
                                zaehler++;
                                }
                            v_idx[counter] = nv_idx;
                            tr_idx[counter - 2] = tic;
                            counter++;
                            }
                        }
                    }

                if (!check_tic)
                    continue;

                if (have_to_check_surrounding)
                    {
                    for (auto& force : m_forces)
                        energyDifference += force->energyDiffSurrounding(h_rtag.data[v_idx[0]],
                                                                         h_rtag.data[v_idx[1]],
                                                                         h_rtag.data[v_idx[2]],
                                                                         h_rtag.data[v_idx[3]],
                                                                         h_rtag.data[v_idx[4]],
                                                                         h_rtag.data[v_idx[5]],
                                                                         h_rtag.data[v_idx[6]],
                                                                         h_rtag.data[v_idx[7]],
                                                                         type_id);
                    part_func = exp(-m_inv_kT * energyDifference);
                    }
                }

            if (part_func > rand_number)
                {
                // Flip bond
                if (v_idx[2] > v_idx[3])
                    {
                    h_bonds.data[i].tag[0] = v_idx[3];
                    h_bonds.data[i].tag[1] = v_idx[2];

                    h_bonds.data[i].tag[2] = v_idx[0];
                    h_bonds.data[i].tag[3] = v_idx[1];
                    }
                else
                    {
                    h_bonds.data[i].tag[0] = v_idx[2];
                    h_bonds.data[i].tag[1] = v_idx[3];

                    h_bonds.data[i].tag[2] = v_idx[1];
                    h_bonds.data[i].tag[3] = v_idx[0];
                    }

                // Update triagles asociated with the bond
                h_triangles.data[tr_idx[0]].tag[0] = v_idx[0];
                h_triangles.data[tr_idx[0]].tag[1] = v_idx[3];
                h_triangles.data[tr_idx[0]].tag[2] = v_idx[2];

                h_triangles.data[tr_idx[1]].tag[0] = v_idx[1];
                h_triangles.data[tr_idx[1]].tag[1] = v_idx[2];
                h_triangles.data[tr_idx[1]].tag[2] = v_idx[3];

                if (h_bonds.data[b_idx[0]].tag[2] == v_idx[4])
                    h_bonds.data[b_idx[0]].tag[3] = v_idx[3];
                else
                    h_bonds.data[b_idx[0]].tag[2] = v_idx[3];

                if (h_bonds.data[b_idx[1]].tag[2] == v_idx[5])
                    h_bonds.data[b_idx[1]].tag[3] = v_idx[3];
                else
                    h_bonds.data[b_idx[1]].tag[2] = v_idx[3];

                if (h_bonds.data[b_idx[2]].tag[2] == v_idx[6])
                    h_bonds.data[b_idx[2]].tag[3] = v_idx[2];
                else
                    h_bonds.data[b_idx[2]].tag[2] = v_idx[2];

                if (h_bonds.data[b_idx[3]].tag[2] == v_idx[7])
                    h_bonds.data[b_idx[3]].tag[3] = v_idx[2];
                else
                    h_bonds.data[b_idx[3]].tag[2] = v_idx[2];

                // Update triangle neighbors list for the surrounding bonds
                h_neigh_bonds.data[b_idx[0]].x = tr_idx[0];
                h_neigh_bonds.data[b_idx[0]].y = tr_idx[2];

                h_neigh_bonds.data[b_idx[2]].x = tr_idx[0];
                h_neigh_bonds.data[b_idx[2]].y = tr_idx[4];

                h_neigh_bonds.data[b_idx[1]].x = tr_idx[1];
                h_neigh_bonds.data[b_idx[1]].y = tr_idx[3];

                h_neigh_bonds.data[b_idx[3]].x = tr_idx[1];
                h_neigh_bonds.data[b_idx[3]].y = tr_idx[5];

                // Update bond neighbors list for the two triangles
                h_neigh_triags.data[tr_idx[0]].x = i;
                h_neigh_triags.data[tr_idx[0]].y = b_idx[0];
                h_neigh_triags.data[tr_idx[0]].z = b_idx[2];

                h_neigh_triags.data[tr_idx[1]].x = i;
                h_neigh_triags.data[tr_idx[1]].y = b_idx[1];
                h_neigh_triags.data[tr_idx[1]].z = b_idx[3];

                bond_change[getBondPairKey(tag_a, tag_b)] -= 1;
                bond_change[getBondPairKey(tag_c, tag_d)] += 1;

                for (auto& force : m_forces)
                    {
                    force->postcomputeParameter(idx_a, idx_b, idx_c, idx_d, type_id);
                    }
                m_mesh->getMeshBondData()->groupReorder();
                m_mesh->getMeshTriangleData()->groupReorder();
                }
            }
        for (unsigned int s = 0; s < selected.size(); s++)
            {
            unsigned int i = selected[s];
            const typename MeshBond::members_t& bond = h_bonds.data[i];
            for (unsigned int k = 0; k < 4; k++)
                claims[bond.tag[k]] = 0;
            }
        }
    }

namespace detail
    {
void export_MeshDynamicBondUpdater(pybind11::module& m)
    {
    pybind11::bind_vector<std::vector<std::shared_ptr<MeshForceCompute>>>(m,
                                                                          "MeshForceComputeList");
    pybind11::class_<MeshDynamicBondUpdater, Updater, std::shared_ptr<MeshDynamicBondUpdater>>(
        m,
        "MeshDynamicBondUpdater")
        .def(pybind11::init<std::shared_ptr<SystemDefinition>,
                            std::shared_ptr<Trigger>,
                            std::shared_ptr<MeshDefinition>,
                            unsigned int,
                            Scalar,
                            Scalar>())
        .def_property_readonly("forces", &MeshDynamicBondUpdater::getForces)
        .def_property("kT", &MeshDynamicBondUpdater::getkT, &MeshDynamicBondUpdater::setkT)
        .def_property("rounds_per_bond",
                      &MeshDynamicBondUpdater::getRPB,
                      &MeshDynamicBondUpdater::setRPB)
        .def_property("selection_fraction",
                      &MeshDynamicBondUpdater::getSF,
                      &MeshDynamicBondUpdater::setSF);
    }

    } // end namespace detail
    } // end namespace md
    } // end namespace hoomd
