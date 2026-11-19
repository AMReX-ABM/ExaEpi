/*! @file InteractionModWork.H
 * \brief Contains the class describing agent interactions at work
 */

#ifndef _INTERACTION_MOD_WORK_H_
#define _INTERACTION_MOD_WORK_H_

#include "AgentDefinitions.H"
#include "InteractionModel.H"

using namespace amrex;

#ifndef FAST_INTERACTIONS
template <typename ParticleType>
struct GetWorkerBin {
    GpuArray<Real, AMREX_SPACEDIM> plo;
    GpuArray<Real, AMREX_SPACEDIM> dxi;
    Box domain;
    IntVect bin_size;
    Box box;
    int max_wg;

    AMREX_GPU_HOST_DEVICE
    unsigned int operator()(const ParticleType& p) const noexcept {
        Box tbx;
        auto iv = getParticleCell(p, plo, dxi, domain);
        auto tid = getTileIndex(iv, box, true, bin_size, tbx);
        auto wg = p.idata(0);
        return static_cast<unsigned int>(tid * max_wg + wg);
    }
};

/*! \brief One-on-one interaction between an infectious agent and a susceptible agent.
 *
 * This function defines the one-on-one interaction between an infectious agent and a
 * susceptible agent at work. */
template <typename PTDType>
struct BinaryInteractionWork {
    AMREX_GPU_HOST_DEVICE
    ParticleReal operator()(const int infectious_i, const int susceptible_i, const PTDType& a_ptd,
                            const DiseaseParm* const a_lparm, const Real a_work_scale) const noexcept {
        AMREX_ALWAYS_ASSERT(a_ptd.m_idata[IntIdx::workgroup][infectious_i] == a_ptd.m_idata[IntIdx::workgroup][susceptible_i]);
        AMREX_ALWAYS_ASSERT(a_ptd.m_idata[IntIdx::work_i][infectious_i] == a_ptd.m_idata[IntIdx::work_i][susceptible_i] &&
                            a_ptd.m_idata[IntIdx::work_j][infectious_i] == a_ptd.m_idata[IntIdx::work_j][susceptible_i]);
        // infect *= i_mask;
        // infect *= j_mask;
        return a_lparm->xmit_work * a_work_scale;
    }
};
#endif

/*! \brief Agents that interact at work; educators whose school is closed (#IntIdx::school_closed) stay home */
template <typename PTDType>
struct WorkCandidate {
    AMREX_GPU_HOST_DEVICE
    bool operator()(const int idx, const PTDType& ptd) const noexcept {
        return !inHospital(idx, ptd) && ptd.m_idata[IntIdx::work_i][idx] >= 0 && ptd.m_idata[IntIdx::workgroup][idx] > 0 &&
               !ptd.m_idata[IntIdx::withdrawn][idx] && ptd.m_idata[IntIdx::air_travel][idx] < 0 &&
               ptd.m_idata[IntIdx::random_travel][idx] < 0 && ptd.m_idata[IntIdx::school_closed][idx] == 0;
    }
};

/*! \brief Class describing agent interactions at work */
template <typename PCType, typename PTDType, typename PType>
class InteractionModWork : public InteractionModel<PCType, PTDType, PType> {
  public:
    /*! \brief null constructor */
    InteractionModWork (bool _fast_bin) : InteractionModel<PCType, PTDType, PType>(_fast_bin) {}

    /*! \brief default destructor */
    virtual ~InteractionModWork() = default;

    /*! \brief Simulate agent interaction at work */
    virtual void interactAgents (PCType& agents, MultiFab&) override {
#ifdef FAST_INTERACTIONS
        fastInteractWork(agents);
#else
        interactAgentsImpl<InteractionModWork<PCType, PTDType, PType>, PCType, PTDType, WorkCandidate<PTDType>,
                           BinaryInteractionWork<PTDType>>(*this, agents, IntIdx::workgroup);
#endif
    }

    void fastInteractWork(PCType& agents);
};

template <typename PCType, typename PTDType, typename PType>
void InteractionModWork<PCType, PTDType, PType>::fastInteractWork (PCType& agents) {
    BL_PROFILE(__func__);
    int n_disease = agents.numDiseases();

    WorkCandidate<PTDType> isCandidate;

    Vector<Gpu::DeviceVector<int>> infected_workgroup_d(OMP_MAX_THREADS);
    Vector<Gpu::DeviceVector<int>> infected_workgroup_asymp_d(OMP_MAX_THREADS);

    for (int lev = 0; lev < agents.numLevels(); ++lev) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi = agents.MakeMFIter(lev); mfi.isValid(); ++mfi) {
            auto& ptile = agents.ParticlesAt(lev, mfi);

            const auto& ptd = ptile.getParticleTileData();
            const auto np = ptile.GetArrayOfStructs().numParticles();
            if (np == 0) { continue; }

            auto& soa = ptile.GetStructOfArrays();
            auto workgroup_ptr = soa.GetIntData(IntIdx::workgroup).data();
            auto naics_ptr = soa.GetIntData(IntIdx::naics).data();

            GetCommunityIndex<PTDType> getCommunityIndex;
            getCommunityIndex.init(agents.Geom(lev), mfi.tilebox(), agents.comm_mf[mfi].array());
            auto plo = getCommunityIndex.plo;
            auto dxi = getCommunityIndex.dxi;
            auto domain = getCommunityIndex.domain;
            auto valid_box = getCommunityIndex.valid_box;
            auto bin_size = getCommunityIndex.bin_size;
            auto comm_to_local_index_d = getCommunityIndex.comm_to_local_index_d;

            int max_communities = getCommunityIndex.max();
            int max_workgroup = agents.getMaxGroup(IntIdx::workgroup) + 1;
            int max_naics = agents.getMaxGroup(IntIdx::naics) + 1;

            infected_workgroup_d[OMP_THREAD_NUM].resize(max_communities * max_workgroup * max_naics);
            auto infected_workgroup_d_ptr = infected_workgroup_d[OMP_THREAD_NUM].data();

            infected_workgroup_asymp_d[OMP_THREAD_NUM].resize(max_communities * max_workgroup * max_naics);
            auto infected_workgroup_asymp_d_ptr = infected_workgroup_asymp_d[OMP_THREAD_NUM].data();

            // Print() << mfi.tilebox() << " np " << np << " max communities " << max_communities
            //         << " max workgroup " << max_workgroup << " max naics " << max_naics
            //         << " workgroup vector size " << max_communities * max_workgroup * max_naics
            //         << "\n";
            for (int d = 0; d < n_disease; d++) {
                devMemset(infected_workgroup_d_ptr, 0, infected_workgroup_d[OMP_THREAD_NUM].size() * sizeof(int));
                devMemset(infected_workgroup_asymp_d_ptr, 0, infected_workgroup_asymp_d[OMP_THREAD_NUM].size() * sizeof(int));

                auto prob_ptr = soa.GetRealData(RealIdx::nattribs + r0(d) + RealIdxDisease::prob).data();
                auto lparm = agents.getDiseaseParameters_d(d);
                auto lparm_h = agents.getDiseaseParameters_h(d);
                auto weatherIdxPtr = soa.GetIntData(IntIdx::weatherLookup).data();
                auto varVec = agents.awd != nullptr ? agents.awd->varVec.data() : nullptr;
                auto weather_model = agents.m_weather_model;
                bool a_do_weather = agents.m_do_weather;
                Real infect = 1.0_rt - lparm_h->vac_eff;
                auto d_ptr = getCommunityIndex.comm_to_local_index_d.data();

                ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) noexcept {
                    if (isInfectious(i, ptd, d) && isCandidate(i, ptd)) {
                        Box tbx;
                        auto iv = getParticleCell(ptd, i, plo, dxi, domain);
                        auto tidx = getTileIndex(iv, valid_box, true, bin_size, tbx);
                        auto community = d_ptr[tidx];
                        int wgroup_i = (community * max_workgroup + workgroup_ptr[i]) * max_naics + naics_ptr[i];
                        if (isAsymptomatic(i, ptd, d) || isPresymptomatic(i, ptd, d)) {
                            Gpu::Atomic::AddNoRet(&infected_workgroup_asymp_d_ptr[wgroup_i], 1);
                        } else {
                            Gpu::Atomic::AddNoRet(&infected_workgroup_d_ptr[wgroup_i], 1);
                        }
                    }
                });
                Gpu::synchronize();

                ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) noexcept {
                    if (isSusceptible(i, ptd, d) && isCandidate(i, ptd)) {
                        Box tbx;
                        auto iv = getParticleCell(ptd, i, plo, dxi, domain);
                        auto tidx = getTileIndex(iv, valid_box, true, bin_size, tbx);
                        auto community = d_ptr[tidx];
                        int wgroup_i = (community * max_workgroup + workgroup_ptr[i]) * max_naics + naics_ptr[i];
                        int num_infected_workgroup = infected_workgroup_d_ptr[wgroup_i];
                        Real weather_scale = 1.0_rt;
                        if (a_do_weather && varVec != nullptr && weatherIdxPtr[i] >= 0) {
                            weatherVars wvar = varVec[weatherIdxPtr[i]];
                            weather_scale = weather_model(wvar);
                        }
                        Real workgroup_prob = 1.0_prt - infect * lparm->xmit_work * weather_scale;
                        prob_ptr[i] *= static_cast<ParticleReal>(std::pow(workgroup_prob, num_infected_workgroup));
                        int num_infected_workgroup_asymp = infected_workgroup_asymp_d_ptr[wgroup_i];
                        Real workgroup_prob_asymp =
                                1.0_prt - lparm->asymp_relative_inf * infect * lparm->xmit_work * weather_scale;
                        prob_ptr[i] *= static_cast<ParticleReal>(std::pow(workgroup_prob_asymp, num_infected_workgroup_asymp));
                    }
                });
                Gpu::synchronize();
            }
        }
    }
}

#endif
