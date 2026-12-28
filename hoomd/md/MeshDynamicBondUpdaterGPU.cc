// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "MeshDynamicBondUpdaterGPU.h"
#include "MeshDynamicBondUpdaterGPU.cuh"
#include "hoomd/RNGIdentifiers.h"
#include "hoomd/RandomNumbers.h"

#include <algorithm>
#include <cmath>

/*! \file MeshDynamicBondUpdaterGPU.cc
    \brief Contains code for the MeshDynamicBondUpdaterGPU class
*/

using namespace std;

namespace hoomd
    {
namespace md
    {
MeshDynamicBondUpdaterGPU::MeshDynamicBondUpdaterGPU(std::shared_ptr<SystemDefinition> sysdef,
                                                     std::shared_ptr<Trigger> trigger,
                                                     std::shared_ptr<MeshDefinition> mesh,
                                                     unsigned int rounds_per_bond,
                                                     Scalar selection_fraction,
                                                     Scalar T)
    : MeshDynamicBondUpdater(sysdef, trigger, mesh, rounds_per_bond, selection_fraction, T)
    {
    if (!m_exec_conf->isCUDAEnabled())
        {
        throw std::runtime_error("Creating a MeshDynamicBondUpdaterGPU with no GPU.");
        }

    m_tuner_select.reset(new Autotuner<1>({AutotunerBase::makeBlockSizeRange(m_exec_conf)},
                                         m_exec_conf,
                                         "mesh_bond_select"));

    m_tuner_candidate.reset(new Autotuner<1>({AutotunerBase::makeBlockSizeRange(m_exec_conf)},
                                         m_exec_conf,
                                         "mesh_bond_candidate"));

    m_tuner_neighbors.reset(
        new Autotuner<1>({AutotunerBase::makeBlockSizeRange(m_exec_conf)},
                         m_exec_conf,
                         "mesh_bond_neighbors"));

    m_tuner_flip.reset(new Autotuner<1>({AutotunerBase::makeBlockSizeRange(m_exec_conf)},
                                         m_exec_conf,
                                         "mesh_bond_flip"));

    m_autotuners.insert(m_autotuners.end(),
                        {m_tuner_select, m_tuner_candidate, m_tuner_neighbors, m_tuner_flip});

    }

MeshDynamicBondUpdaterGPU::~MeshDynamicBondUpdaterGPU()
    {
    m_exec_conf->msg->notice(5) << "Destroying MeshDynamicBondUpdaterGPU" << endl;
    }

/*! \param timestep Current time step of the simulation
 */
void MeshDynamicBondUpdaterGPU::update(uint64_t timestep)
    {
    Updater::update(timestep);

    if (m_mesh->getMeshBondData()->getN() == 0)
        return;

    resizeArrays();

    for (auto& force : m_forces)
        force->precomputeParameter();

    // every bond is selected rounds_per_bond times on average
    const unsigned int n_rounds = std::max(
        1u,
        static_cast<unsigned int>(std::round(m_rounds_per_bond / m_selection_fraction)));

    for (unsigned int round = 0; round < n_rounds; round++)
        {
        selectBonds(timestep, round);
        findCandidates();
        findNeighborhoods();
        computeEnergyDiffs();

        if (acceptFlips(timestep, round) > 0)
            {
            flipBonds();

            // the bond table is rebuilt the next time it is accessed
            m_mesh->getMeshBondData()->groupReorder();
            m_mesh->getMeshTriangleData()->groupReorder();
            }
        }
    }

void MeshDynamicBondUpdaterGPU::resizeArrays()
    {
    const size_t n_bonds = m_mesh->getMeshBondData()->getN();
    const size_t n_tags = m_pdata->getMaximumTag() + 1;

    if (m_selected.getNumElements() != n_bonds)
        {
        GPUArray<unsigned int> selected(n_bonds, m_exec_conf);
        m_selected.swap(selected);
        GPUArray<unsigned int> candidates(n_bonds, m_exec_conf);
        m_candidates.swap(candidates);
        GPUArray<unsigned int> flip_vertices(8 * n_bonds, m_exec_conf);
        m_flip_vertices.swap(flip_vertices);
        GPUArray<unsigned int> flip_triangles(6 * n_bonds, m_exec_conf);
        m_flip_triangles.swap(flip_triangles);
        GPUArray<unsigned int> flip_bonds(4 * n_bonds, m_exec_conf);
        m_flip_bonds.swap(flip_bonds);
        GPUArray<Scalar> energy_diff(n_bonds, m_exec_conf);
        m_energy_diff.swap(energy_diff);
        }

    if (m_claims.getNumElements() != n_tags)
        {
        GPUArray<unsigned int> claims(n_tags, m_exec_conf);
        m_claims.swap(claims);
        }
    }

void MeshDynamicBondUpdaterGPU::selectBonds(uint64_t timestep, unsigned int round)
    {
    ArrayHandle<unsigned int> d_selected(m_selected,
                                         access_location::device,
                                         access_mode::overwrite);
    ArrayHandle<unsigned int> d_claims(m_claims, access_location::device, access_mode::overwrite);
    ArrayHandle<typename MeshBond::members_t> d_bonds(
        m_mesh->getMeshBondData()->getMembersArray(),
        access_location::device,
        access_mode::read);

    m_tuner_select->begin();
    kernel::gpu_mesh_flip_select_and_claim(d_selected.data,
                                       d_claims.data,
                                       static_cast<unsigned int>(m_claims.getNumElements()),
                                       d_bonds.data,
                                       m_mesh->getMeshBondData()->getN(),
                                       timestep,
                                       m_sysdef->getSeed(),
                                       m_exec_conf->getRank(),
                                       round,
                                       m_selection_fraction,
                                       m_tuner_select->getParam()[0]);
    if (m_exec_conf->isCUDAErrorCheckingEnabled())
        CHECK_CUDA_ERROR();
    m_tuner_select->end();
    }

void MeshDynamicBondUpdaterGPU::findCandidates()
    {
    // get the table before acquiring any handle, rebuilding it accesses the members and rtags
    const GPUArray<typename MeshBond::members_t>& gpu_meshbond_list
        = m_mesh->getMeshBondData()->getGPUTable();
    const Index2D& table_indexer = m_mesh->getMeshBondData()->getGPUTableIndexer();

    ArrayHandle<typename MeshBond::members_t> d_meshbondlist(gpu_meshbond_list,
                                                             access_location::device,
                                                             access_mode::read);
    ArrayHandle<unsigned int> d_meshbond_pos_list(m_mesh->getMeshBondData()->getGPUPosTable(),
                                                  access_location::device,
                                                  access_mode::read);
    ArrayHandle<unsigned int> d_n_meshbond(m_mesh->getMeshBondData()->getNGroupsArray(),
                                           access_location::device,
                                           access_mode::read);
    ArrayHandle<typename MeshBond::members_t> d_bonds(
        m_mesh->getMeshBondData()->getMembersArray(),
        access_location::device,
        access_mode::read);

    ArrayHandle<Scalar4> d_pos(m_pdata->getPositions(), access_location::device, access_mode::read);
    ArrayHandle<unsigned int> d_rtag(m_pdata->getRTags(),
                                     access_location::device,
                                     access_mode::read);
    ArrayHandle<unsigned int> d_selected(m_selected, access_location::device, access_mode::read);
    ArrayHandle<unsigned int> d_claims(m_claims, access_location::device, access_mode::read);
    ArrayHandle<unsigned int> d_candidates(m_candidates,
                                           access_location::device,
                                           access_mode::overwrite);

    m_tuner_candidate->begin();
    kernel::gpu_mesh_flip_candidates(d_candidates.data,
                                     d_selected.data,
                                     d_claims.data,
                                     d_bonds.data,
                                     m_mesh->getMeshBondData()->getN(),
                                     d_pos.data,
                                     d_rtag.data,
                                     m_pdata->getGlobalBox(),
                                     d_meshbondlist.data,
                                     table_indexer,
                                     d_meshbond_pos_list.data,
                                     d_n_meshbond.data,
                                     m_tuner_candidate->getParam()[0]);
    if (m_exec_conf->isCUDAErrorCheckingEnabled())
        CHECK_CUDA_ERROR();
    m_tuner_candidate->end();
    }

void MeshDynamicBondUpdaterGPU::findNeighborhoods()
    {
    ArrayHandle<unsigned int> d_candidates(m_candidates,
                                           access_location::device,
                                           access_mode::readwrite);
    ArrayHandle<unsigned int> d_flip_vertices(m_flip_vertices,
                                              access_location::device,
                                              access_mode::overwrite);
    ArrayHandle<unsigned int> d_flip_triangles(m_flip_triangles,
                                               access_location::device,
                                               access_mode::overwrite);
    ArrayHandle<unsigned int> d_flip_bonds(m_flip_bonds,
                                           access_location::device,
                                           access_mode::overwrite);
    ArrayHandle<typename MeshBond::members_t> d_bonds(
        m_mesh->getMeshBondData()->getMembersArray(),
        access_location::device,
        access_mode::read);
    ArrayHandle<typename Angle::members_t> d_triangles(
        m_mesh->getMeshTriangleData()->getMembersArray(),
        access_location::device,
        access_mode::read);
    ArrayHandle<uint2> d_neigh_bonds(m_mesh->getNeighToBond(),
                                     access_location::device,
                                     access_mode::read);
    ArrayHandle<uint3> d_neigh_triangles(m_mesh->getNeighToTriag(),
                                         access_location::device,
                                         access_mode::read);

    m_tuner_neighbors->begin();
    kernel::gpu_mesh_flip_neighbors(d_candidates.data,
                                    d_flip_vertices.data,
                                    d_flip_triangles.data,
                                    d_flip_bonds.data,
                                    d_bonds.data,
                                    d_triangles.data,
                                    d_neigh_bonds.data,
                                    d_neigh_triangles.data,
                                    m_mesh->getMeshBondData()->getN(),
                                    m_tuner_neighbors->getParam()[0]);
    if (m_exec_conf->isCUDAErrorCheckingEnabled())
        CHECK_CUDA_ERROR();
    m_tuner_neighbors->end();
    }

void MeshDynamicBondUpdaterGPU::computeEnergyDiffs() // temporarily
    {
    m_energy_diff.zeroFill();

    for (auto& force : m_forces)
        {
        if (force->hasEnergyDiffGPU())
            force->addEnergyDiffGPU(m_energy_diff, m_candidates, m_flip_vertices);
        }
    }


unsigned int MeshDynamicBondUpdaterGPU::acceptFlips(uint64_t timestep, unsigned int round)
    {
    ArrayHandle<unsigned int> h_candidates(m_candidates,
                                           access_location::host,
                                           access_mode::readwrite);
    ArrayHandle<typeval_t> h_typeval(m_mesh->getMeshBondData()->getTypeValArray(),
                                     access_location::host,
                                     access_mode::read);
    ArrayHandle<unsigned int> h_rtag(m_pdata->getRTags(), access_location::host, access_mode::read);
    ArrayHandle<unsigned int> h_flip_vertices(m_flip_vertices,
                                              access_location::host,
                                              access_mode::read);

    ArrayHandle<Scalar> h_energy_diff(m_energy_diff, access_location::host, access_mode::read);

    bool have_to_check_surrounding = false;
    for (auto& force : m_forces)
        have_to_check_surrounding |= force->checkSurrounding();

    const uint16_t seed = m_sysdef->getSeed();
    unsigned int n_accepted = 0;

    const unsigned int n_bonds = m_mesh->getMeshBondData()->getN();
    for (unsigned int i = 0; i < n_bonds; i++)
        {
        if (!h_candidates.data[i])
            continue;

        std::array<unsigned int, 8> idx;
        for (unsigned int k = 0; k < 8; k++)
            idx[k] = h_rtag.data[h_flip_vertices.data[k * n_bonds + i]];
        const unsigned int type_id = h_typeval.data[i].type;

        // potentials without a GPU kernel are evaluated here
        Scalar energy_difference = h_energy_diff.data[i];
        for (auto& force : m_forces)
            {
            if (!force->hasEnergyDiffGPU())
                energy_difference += force->energyDiff(idx[0], idx[1], idx[2], idx[3], type_id);
            }

        if (have_to_check_surrounding)
            {
            for (auto& force : m_forces)
                {
                if (force->hasEnergyDiffGPU())
                    continue;
                energy_difference += force->energyDiffSurrounding(idx[0],
                                                                  idx[1],
                                                                  idx[2],
                                                                  idx[3],
                                                                  idx[4],
                                                                  idx[5],
                                                                  idx[6],
                                                                  idx[7],
                                                                  type_id);
                }
            }

        RandomGenerator rng(hoomd::Seed(RNGIdentifier::MeshDynamicBondUpdater, timestep, seed),
                            hoomd::Counter(i, round));
        UniformDistribution<Scalar> uniform(0, Scalar(1));

        if (exp(-m_inv_kT * energy_difference) > uniform(rng))
            {
            for (auto& force : m_forces)
                force->postcomputeParameter(idx[0], idx[1], idx[2], idx[3], type_id);
            n_accepted++;
            }
        else
            {
            h_candidates.data[i] = 0;
            }
        }

    return n_accepted;
    }

void MeshDynamicBondUpdaterGPU::flipBonds()
    {
    ArrayHandle<typename MeshBond::members_t> d_bonds(
        m_mesh->getMeshBondData()->getMembersArray(),
        access_location::device,
        access_mode::readwrite);
    ArrayHandle<typename Angle::members_t> d_triangles(
        m_mesh->getMeshTriangleData()->getMembersArray(),
        access_location::device,
        access_mode::readwrite);
    ArrayHandle<uint2> d_neigh_bonds(m_mesh->getNeighToBond(),
                                     access_location::device,
                                     access_mode::readwrite);
    ArrayHandle<uint3> d_neigh_triangles(m_mesh->getNeighToTriag(),
                                         access_location::device,
                                         access_mode::readwrite);
    ArrayHandle<unsigned int> d_accepted(m_candidates, access_location::device, access_mode::read);
    ArrayHandle<unsigned int> d_flip_vertices(m_flip_vertices,
                                              access_location::device,
                                              access_mode::read);
    ArrayHandle<unsigned int> d_flip_triangles(m_flip_triangles,
                                               access_location::device,
                                               access_mode::read);
    ArrayHandle<unsigned int> d_flip_bonds(m_flip_bonds,
                                           access_location::device,
                                           access_mode::read);

    m_tuner_flip->begin();
    kernel::gpu_mesh_flip_apply(d_bonds.data,
                                d_triangles.data,
                                d_neigh_bonds.data,
                                d_neigh_triangles.data,
                                d_accepted.data,
                                d_flip_vertices.data,
                                d_flip_triangles.data,
                                d_flip_bonds.data,
                                m_mesh->getMeshBondData()->getN(),
                                m_tuner_flip->getParam()[0]);
    if (m_exec_conf->isCUDAErrorCheckingEnabled())
        CHECK_CUDA_ERROR();
    m_tuner_flip->end();
    }

namespace detail
    {
void export_MeshDynamicBondUpdaterGPU(pybind11::module& m)
    {
    pybind11::class_<MeshDynamicBondUpdaterGPU,
                     MeshDynamicBondUpdater,
                     std::shared_ptr<MeshDynamicBondUpdaterGPU>>(m, "MeshDynamicBondUpdaterGPU")
        .def(pybind11::init<std::shared_ptr<SystemDefinition>,
                            std::shared_ptr<Trigger>,
                            std::shared_ptr<MeshDefinition>,
                            unsigned int,
                            Scalar,
                            Scalar>());
    }

    } // end namespace detail
    } // end namespace md
    } // end namespace hoomd
