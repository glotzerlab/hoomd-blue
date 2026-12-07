// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "hoomd/Communicator.h"
#include "hoomd/mpcd/RejectionVirtualParticleFiller.h"
#ifdef ENABLE_GPU
#include "hoomd/mpcd/RejectionVirtualParticleFillerGPU.h"
#endif // ENABLE_GPU
#include "hoomd/mpcd/ParallelPlateGeometry.h"

#include "hoomd/SnapshotSystemData.h"
#include "hoomd/test/upp11_config.h"

HOOMD_UP_MAIN()

using namespace hoomd;

//! Check virtual particles filled outside parallel plates with domain decomposition
/*!
 * The box is split 2 x 2 x 2. The walls sit at +/- separation/2 = +/- 7, which cuts the cells
 * containing them exactly in half for a cell size of 2. Each rank holds one wall layer of
 * 5 x 5 cells, so the expected number per rank is density * 25 * a^3 / 2 = 200, and 1600 globally.
 */
template<class F>
void plates_rejection_fill_mpi_test(std::shared_ptr<ExecutionConfiguration> exec_conf)
    {
    UP_ASSERT_EQUAL(exec_conf->getNRanks(), 8);

    const Scalar L = 20.0;
    const Scalar a = 2.0;
    const Scalar separation = 14.0;
    const Scalar density = 2.0;

    std::shared_ptr<SnapshotSystemData<Scalar>> snap(new SnapshotSystemData<Scalar>());
    snap->global_box = std::make_shared<BoxDim>(L);
    snap->particle_data.type_mapping.push_back("A");
    snap->mpcd_data.resize(1);
    snap->mpcd_data.type_mapping.push_back("A");
    snap->mpcd_data.type_mapping.push_back("B");
    snap->mpcd_data.position[0] = vec3<Scalar>(1, 1, 1);
    snap->mpcd_data.velocity[0] = vec3<Scalar>(123, 456, 789);

    std::shared_ptr<DomainDecomposition> decomposition(
        new DomainDecomposition(exec_conf, snap->global_box->getL(), 2, 2, 2));
    std::shared_ptr<SystemDefinition> sysdef(new SystemDefinition(snap, exec_conf, decomposition));
    std::shared_ptr<Communicator> pdata_comm(new Communicator(sysdef, decomposition));
    sysdef->setCommunicator(pdata_comm);

    auto pdata = sysdef->getMPCDParticleData();
    auto cl = std::make_shared<mpcd::CellList>(sysdef, a, false);
    UP_ASSERT_EQUAL(pdata->getNVirtual(), 0);
    UP_ASSERT_EQUAL(pdata->getNVirtualGlobal(), 0);

    auto plates = std::make_shared<const mpcd::ParallelPlateGeometry>(separation, 0.0, true);
    std::shared_ptr<Variant> kT = std::make_shared<VariantConstant>(1.5);
    std::shared_ptr<mpcd::RejectionVirtualParticleFiller<mpcd::ParallelPlateGeometry>> filler
        = std::make_shared<F>(sysdef, "B", density, kT, plates, 0);
    filler->setCellList(cl);

    /*
     * Every virtual particle must be in this rank's box and in the solid
     */
    filler->fill(0);
        {
        ArrayHandle<Scalar4> h_pos(pdata->getPositions(), access_location::host, access_mode::read);
        const BoxDim& box = sysdef->getParticleData()->getBox();
        unsigned int N_out(0);
        for (unsigned int i = 0; i < pdata->getNVirtual(); ++i)
            {
            const unsigned int idx = pdata->getN() + i;
            UP_ASSERT(h_pos.data[idx].x >= box.getLo().x && h_pos.data[idx].x < box.getHi().x);
            UP_ASSERT(h_pos.data[idx].y >= box.getLo().y && h_pos.data[idx].y < box.getHi().y);
            UP_ASSERT(h_pos.data[idx].z >= box.getLo().z && h_pos.data[idx].z < box.getHi().z);

            const Scalar y = h_pos.data[idx].y;
            if (std::abs(y) >= Scalar(0.5) * separation)
                ++N_out;
            }
        UP_ASSERT_EQUAL(N_out, pdata->getNVirtual());
        }

    /*
     * Average number of virtual particles on each rank and globally
     */
    Scalar N_avg_rank(0);
    Scalar N_avg_global(0);
    const unsigned int num_samples(500);
    for (unsigned int t = 0; t < num_samples; ++t)
        {
        pdata->removeVirtualParticles();
        UP_ASSERT_EQUAL(pdata->getNVirtualGlobal(), 0);
        filler->fill(1 + t);

        N_avg_rank += pdata->getNVirtual();
        N_avg_global += pdata->getNVirtualGlobal();
        }
    N_avg_rank /= num_samples;
    N_avg_global /= num_samples;

    // the counts are Poisson, so the standard error of the mean is sqrt(N_exp/num_samples);
    // quoted at 4 sigma, and UP_ASSERT_CLOSE takes a percentage
    const Scalar N_exp_rank = 200.0;
    const Scalar N_exp_global = 1600.0;
    UP_ASSERT_CLOSE(N_avg_rank, N_exp_rank, 4 * std::sqrt(N_exp_rank / num_samples) / N_exp_rank);
    UP_ASSERT_CLOSE(N_avg_global,
                    N_exp_global,
                    4 * std::sqrt(N_exp_global / num_samples) / N_exp_global);
    }

UP_TEST(plates_rejection_fill_mpi)
    {
    plates_rejection_fill_mpi_test<
        mpcd::RejectionVirtualParticleFiller<mpcd::ParallelPlateGeometry>>(
        std::make_shared<ExecutionConfiguration>(ExecutionConfiguration::CPU));
    }
#ifdef ENABLE_GPU
UP_TEST(plates_rejection_fill_mpi_gpu)
    {
    plates_rejection_fill_mpi_test<
        mpcd::RejectionVirtualParticleFillerGPU<mpcd::ParallelPlateGeometry>>(
        std::make_shared<ExecutionConfiguration>(ExecutionConfiguration::GPU));
    }
#endif // ENABLE_GPU
