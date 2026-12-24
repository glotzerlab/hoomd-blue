// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#include "hoomd/Communicator.h"
#include "hoomd/mpcd/RejectionVirtualParticleFiller.h"
#ifdef ENABLE_GPU
#include "hoomd/mpcd/RejectionVirtualParticleFillerGPU.h"
#endif // ENABLE_GPU
#include "hoomd/mpcd/ParallelPlateGeometry.h"
#include "hoomd/mpcd/SphereGeometry.h"

#include "hoomd/SnapshotSystemData.h"
#include "hoomd/test/upp11_config.h"

HOOMD_UP_MAIN()

using namespace hoomd;

template<class F>
void sphere_rejection_fill_mpi_test(std::shared_ptr<ExecutionConfiguration> exec_conf)
    {
    UP_ASSERT_EQUAL(exec_conf->getNRanks(), 8);

    std::shared_ptr<SnapshotSystemData<Scalar>> snap(new SnapshotSystemData<Scalar>());
    snap->global_box = std::make_shared<BoxDim>(20.0);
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
    const Scalar a = 2.0;
    auto cl = std::make_shared<mpcd::CellList>(sysdef, a, false);
    // There should be no virtual particles in the system at this point
    UP_ASSERT_EQUAL(pdata->getNVirtual(), 0);
    UP_ASSERT_EQUAL(pdata->getNVirtualGlobal(), 0);

    // create a spherical confinement of radius 5.0
    const Scalar r = 5.0;
    auto sphere = std::make_shared<const mpcd::SphereGeometry>(r, true);
    std::shared_ptr<Variant> kT = std::make_shared<VariantConstant>(1.5);
    std::shared_ptr<mpcd::RejectionVirtualParticleFiller<mpcd::SphereGeometry>> filler
        = std::make_shared<F>(sysdef, "B", 2.0, kT, sphere, 0);
    filler->setCellList(cl);

    // grid shifting is off, so a marked cell touches the sphere and a particle in it can be at most
    // one cell diagonal away from the surface
    const Scalar r_out = r + a * std::sqrt(Scalar(3.0));

    /*
     * Test basic filling up for this cell list
     */
    filler->fill(0);
    // classification runs once inside the first fill, and the count is held for the next fills
    const unsigned int num_fill_cells_0 = filler->getNumFillCells();
        {
        ArrayHandle<Scalar4> h_pos(pdata->getPositions(), access_location::host, access_mode::read);
        const BoxDim& box = sysdef->getParticleData()->getBox();
        // check if the virtual particles are outside the sphere
        unsigned int N_out(0);
        for (unsigned int i = 0; i < pdata->getNVirtual(); ++i)
            {
            const unsigned int idx = pdata->getN() + i;
            // check if the virtual particles are in the box
            UP_ASSERT(h_pos.data[idx].x >= box.getLo().x && h_pos.data[idx].x < box.getHi().x);
            UP_ASSERT(h_pos.data[idx].y >= box.getLo().y && h_pos.data[idx].y < box.getHi().y);
            UP_ASSERT(h_pos.data[idx].z >= box.getLo().z && h_pos.data[idx].z < box.getHi().z);

            Scalar3 pos = make_scalar3(h_pos.data[idx].x, h_pos.data[idx].y, h_pos.data[idx].z);
            const Scalar r2 = dot(pos, pos);
            if (r2 > r * r && r2 < r_out * r_out)
                ++N_out;
            }
        UP_ASSERT_EQUAL(N_out, pdata->getNVirtual());
        }

    /*
     * Test avg. number of virtual particles on each rank by filling up the system
     */
    Scalar N_avg(0);
    Scalar N_shell(0);
    unsigned int num_samples(500);
    for (unsigned int t = 0; t < num_samples; ++t)
        {
        pdata->removeVirtualParticles();
        UP_ASSERT_EQUAL(pdata->getNVirtualGlobal(), 0);
        filler->fill(1 + t);

        ArrayHandle<Scalar4> h_pos(pdata->getPositions(), access_location::host, access_mode::read);
        unsigned int N_out(0);
        for (unsigned int i = 0; i < pdata->getNVirtual(); ++i)
            {
            const unsigned int idx = pdata->getN() + i;
            const Scalar3 pos
                = make_scalar3(h_pos.data[idx].x, h_pos.data[idx].y, h_pos.data[idx].z);
            const Scalar r2 = dot(pos, pos);
            if (r2 > r * r)
                {
                ++N_out;
                if (r2 < r_out * r_out)
                    ++N_shell;
                }
            }
        // check whether all virtual particles are outside the sphere
        UP_ASSERT_EQUAL(N_out, pdata->getNVirtual());
        N_avg += N_out;
        }
    N_avg /= num_samples;
    N_shell /= num_samples;

    // the number of filled cells should not change between fills
    UP_ASSERT_EQUAL(filler->getNumFillCells(), num_fill_cells_0);

    // every particle lies within the shell the marked cells occupy, so this should equal N_avg
    UP_ASSERT_EQUAL(N_shell, N_avg);
    }

template<class F>
void plates_rejection_fill_mpi_test(std::shared_ptr<ExecutionConfiguration> exec_conf)
    {
    UP_ASSERT_EQUAL(exec_conf->getNRanks(), 8);

    const Scalar L = 20.0;
    const Scalar a = 2.0;
    const Scalar separation = 14.0;
    const Scalar density = 2.0;

    const Scalar N_exp_rank = density * Scalar(0.5) * 25 * a * a * a;
    const Scalar N_exp_global = 8 * N_exp_rank;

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
     * Test basic filling up for this cell list
     */
    filler->fill(0);
        {
        ArrayHandle<Scalar4> h_pos(pdata->getPositions(), access_location::host, access_mode::read);
        const BoxDim& box = sysdef->getParticleData()->getBox();
        // check if the virtual particles are in the box of this rank and in the walls
        unsigned int N_out(0);
        for (unsigned int i = 0; i < pdata->getNVirtual(); ++i)
            {
            const unsigned int idx = pdata->getN() + i;
            // check if the virtual particles are in the box
            UP_ASSERT(h_pos.data[idx].x >= box.getLo().x && h_pos.data[idx].x < box.getHi().x);
            UP_ASSERT(h_pos.data[idx].y >= box.getLo().y && h_pos.data[idx].y < box.getHi().y);
            UP_ASSERT(h_pos.data[idx].z >= box.getLo().z && h_pos.data[idx].z < box.getHi().z);

            const Scalar y = h_pos.data[idx].y;
            if (std::abs(y) >= Scalar(0.5) * separation && std::abs(y) < Scalar(0.5) * L)
                ++N_out;
            }
        UP_ASSERT_EQUAL(N_out, pdata->getNVirtual());
        }

    /*
     * Test avg. number of virtual particles on each rank by filling up the system
     */
    Scalar N_avg_rank(0);
    Scalar N_avg_global(0);
    unsigned int num_samples(500);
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

    // the count per fill is Poisson, so the standard error of the mean is sqrt(N_exp/num_samples);
    // quoted at 4 sigma
    const Scalar tol_N_rank = 4 * std::sqrt(N_exp_rank / num_samples) / N_exp_rank;
    const Scalar tol_N_global = 4 * std::sqrt(N_exp_global / num_samples) / N_exp_global;
    UP_ASSERT_CLOSE(N_avg_rank, N_exp_rank, tol_N_rank);
    UP_ASSERT_CLOSE(N_avg_global, N_exp_global, tol_N_global);
    }

UP_TEST(sphere_rejection_fill_mpi)
    {
    sphere_rejection_fill_mpi_test<mpcd::RejectionVirtualParticleFiller<mpcd::SphereGeometry>>(
        std::make_shared<ExecutionConfiguration>(ExecutionConfiguration::CPU));
    }

UP_TEST(plates_rejection_fill_mpi)
    {
    plates_rejection_fill_mpi_test<
        mpcd::RejectionVirtualParticleFiller<mpcd::ParallelPlateGeometry>>(
        std::make_shared<ExecutionConfiguration>(ExecutionConfiguration::CPU));
    }

#ifdef ENABLE_GPU
UP_TEST(sphere_rejection_fill_mpi_gpu)
    {
    sphere_rejection_fill_mpi_test<mpcd::RejectionVirtualParticleFillerGPU<mpcd::SphereGeometry>>(
        std::make_shared<ExecutionConfiguration>(ExecutionConfiguration::GPU));
    }

UP_TEST(plates_rejection_fill_mpi_gpu)
    {
    plates_rejection_fill_mpi_test<
        mpcd::RejectionVirtualParticleFillerGPU<mpcd::ParallelPlateGeometry>>(
        std::make_shared<ExecutionConfiguration>(ExecutionConfiguration::GPU));
    }
#endif // ENABLE_GPU
