/*! @file AgentContainer.H
    \brief Contains #AgentContainer class and related structs
*/
#ifndef AGENT_CONTAINER_H_
#define AGENT_CONTAINER_H_

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_IntVect.H>
#include <AMReX_Particles.H>
#include <AMReX_Vector.H>
#include <AMReX_iMultiFab.H>

#include "AgentDefinitions.H"
#include "AirTravelFlow.H"
#include "DiseaseCoupling.H"
#include "DiseaseParm.H"
#include "DiseaseStatus.H"
#include "HospitalModel.H"
#include "InteractionModelLibrary.H"
#include "Utils.H"
#include "WeatherData.H"

class HospitalData;

/*! \brief Derived class from ParticleContainer that defines agents and their functions */
class AgentContainer : public amrex::ParticleContainer<0, 0, RealIdx::nattribs, IntIdx::nattribs> {

    using PCType = AgentContainer;
    using PType = ParticleType;
    using PTileType = ParticleTileType;
    using PTDType = PTileType::ParticleTileDataType;
    using IntModel = InteractionModel<PCType, PTDType, PType>;

    using MFPtr = std::unique_ptr<MultiFab>;
    using MFPtrVec = std::vector<MFPtr>;

  public:
    AgentContainer(const amrex::Geometry& a_geom, const amrex::DistributionMapping& a_dmap, const amrex::BoxArray& a_ba,
                   const int& a_num_diseases, const std::vector<std::string>& a_disease_names, const bool fast,
                   const short a_ic_type);

    /*! \brief Destructor (defined in HospitalData.cpp where the unique_ptr<HospitalData> member's
     *  incomplete type is complete). */
    ~AgentContainer();

    void morningCommute(amrex::MultiFab&);

    void eveningCommute(amrex::MultiFab&);

    void interactDay(amrex::MultiFab&);

    void interactEvening(amrex::MultiFab&);

    void interactNight(amrex::MultiFab&);

    void moveAirTravel(const amrex::iMultiFab& unit_mf, AirTravelFlow& air, DemographicData& demo);

    void setAirTravel(const iMultiFab& unit_mf, AirTravelFlow& air, DemographicData& demo);

    void moveAgentsRandomWalk();

    void moveRandomTravel(const amrex::Real random_travel_prob);

    void returnRandomTravel();

    void returnAirTravel();

    void updateStatus(MFPtrVec&, int);

    void infectAgents(MFPtrVec&);

    void shelterStart();

    void shelterStop();

    void schoolClosureStart();

    void setSchoolClosed(const int a_closed);

    void schoolClosureStop();

    void generateCellData(amrex::MultiFab& mf, const int ncomp) const;

    std::array<amrex::Long, OutputStatus::nattribs> getTotals(const int);

    std::array<amrex::Long, AgeGroups::total> getNewStatusByAge(const int a_d, const int output_status);

    /*! \brief Per-day medical-worker vs other-worker infection and mortality counts for disease a_d,
     *  for calibrating in-hospital transmission and tracking the medical-worker death toll. Returns
     *  eight rank-summed totals: {medical-worker total, susceptible, newly infected, other-worker
     *  total, susceptible, newly infected, medical-worker deaths (cumulative), other-worker deaths
     *  (cumulative)}. The death counts are appended so the first six are unchanged. Defined in
     *  HospitalData.cpp. */
    std::array<amrex::Long, 8> getMedicalWorkerCounts(const int a_d);

    int getMaxGroup(const int group_idx);

    /*! \brief maximum NAICS index of the agents that can interact at work; with the medical-workers
     *  model, medical workers interact at hospitals instead and are left out */
    int getMaxWorkNAICS();

    void moveAgentsToWork();

    void moveAgentsToHome();

    void setTileSize (IntVect newTileSize) { tile_size = newTileSize; }

    void setActiveWeatherWeek (int week) { activeWeatherWeek = week; }
    void initializeWeatherIndex(const iMultiFab&, ActiveWeather*);
    void initializeWeatherIndex_UrbanPop(const iMultiFab&, ActiveWeather*);
    void advanceWeatherIndex();

    /*! \brief Return flag indicating if agents are at work */
    inline bool isAtWork () const { return m_at_work; }

    /*! \brief Return disease parameters object pointer (host) */
    inline const DiseaseParm* getDiseaseParameters_h (int d /*!< disease index */) const { return m_h_parm[d]; }

    /*! \brief Return disease parameters object pointer (device) */
    inline const DiseaseParm* getDiseaseParameters_d (int d /*!< disease index */) const { return m_d_parm[d]; }

    /*! \brief Return the number of diseases */
    inline int numDiseases () const { return m_num_diseases; }

    void printStudentTeacherCounts() const;

    /*! \brief print the total number of medical workers */
    void printMedicalWorkerCounts() const;

    void printAgeGroupCounts() const;

    /*! \brief return the proportion of medical workers */
    inline amrex::Real medicalWorkersProportion () const { return m_med_workers_prop; }

    /*! \brief whether the medical-workers / hospital-capacity model is active */
    inline bool modelMedicalWorkers () const { return m_model_medical_workers; }

    /*! \brief whether a shelter-in-place order is currently in force */
    inline bool shelterActive () const { return m_shelter_active; }

    /*! \brief shelter-in-place compliance fraction */
    inline amrex::Real shelterCompliance () const { return m_shelter_compliance; }

    /*! \brief initialize the medical-workers model (per-community staffed-bed supply);
     *  call once before the time loop, when agents are at their home communities. For census
     *  initialization with hospital_model.use_HHS_data, pass the per-community FIPS codes
     *  and the county populations so the bed supply is set from real per-county hospital data. */
    void initHospitalCapacityModel(const amrex::iMultiFab* a_fips_mf = nullptr, const DemographicData* a_demo = nullptr);

    /*! \brief reroute hospitalized agents to their assigned hospital community when tract-level
     *  routing is active; no-op otherwise. a_iter (the day) labels the optional transfer log.
     *  Defined in HospitalData.cpp. */
    void rerouteHospitalizedToHospital(int a_iter);

    /*! \brief whether hospitalized agents are routed to hospitals outside their home community
     *  (tract-level hospital data). Defined in HospitalData.cpp. */
    bool hospitalRouting() const;

    /*! \brief update the hospital capacities in each community */
    void updateHospitalCapacities();

    amrex::iMultiFab m_student_counts;
    /// Used only for Census data. A ratio for each school type: none, college, high, middle, elem, daycare
    amrex::GpuArray<int, SchoolType::total> m_student_teacher_ratio = {0, 15, 15, 15, 15, 15};

    /*!< Symptomatic withdrawal compliance rate, day 0, AgeGroups u5, 5-17, 18-29, 30-49, 50-64, 65+*/
    amrex::GpuArray<amrex::Real, AgeGroups::total> m_symptomatic_withdraw_compliance_day_0 = {0.3_rt, 0.3_rt, 0.3_rt,
                                                                                              0.3_rt, 0.3_rt, 0.3_rt};
    /*!< Symptomatic withdrawal compliance rate, day 1 */
    amrex::GpuArray<amrex::Real, AgeGroups::total> m_symptomatic_withdraw_compliance_day_1 = {0.8_rt, 0.6_rt, 0.5_rt,
                                                                                              0.5_rt, 0.5_rt, 0.5_rt};
    /*!< Symptomatic withdrawal compliance rate, day 2 */
    amrex::GpuArray<amrex::Real, AgeGroups::total> m_symptomatic_withdraw_compliance_day_2 = {0.9_rt, 0.8_rt, 0.7_rt,
                                                                                              0.7_rt, 0.7_rt, 0.7_rt};

    int m_num_diseases; /*!< Number of diseases */

    amrex::iMultiFab comm_mf;

    short ic_type;

    int activeWeatherWeek;
    ActiveWeather* awd;

  protected:
    amrex::Real m_shelter_compliance = 0.95_rt; /*!< Shelter-in-place compliance rate */
    bool m_shelter_active = false;              /*!< Whether a shelter-in-place order is in force */

    std::vector<DiseaseParm*> m_h_parm;         /*!< Disease parameters */
    std::vector<DiseaseParm*> m_d_parm;         /*!< Disease parameters (GPU device) */

    std::unique_ptr<DiseaseCouplingParm<PTDType>> m_disease_coupling;

    std::map<ExaEpi::InteractionNames, IntModel*> m_interactions;      /*!< Map of interaction models */
    std::unique_ptr<HospitalModel<PCType, PTDType, PType>> m_hospital; /*!< hospital model */
    amrex::MultiFab m_hosp_data;                                       /*!< Hospital data */

    /*! Flag to indicate if agents are at work */
    bool m_at_work;

    /*! Disease status update model */
    DiseaseStatus<PCType, PTileType, PTDType, PType> m_disease_status;

    Array<int, IntIdx::nattribs> max_attribute_values;
    int m_max_work_naics = -1;

    /*! Whether the medical-workers / hospital-capacity model is active (default off).
     *  When off, the simulation reproduces development: medical workers interact at work
     *  like other workers, no hospital capacity/transmission, baseline hospital mortality. */
    bool m_model_medical_workers = false;

    /*! Proportion of workers who are medical workers, for census initialization (UrbanPop workers
     *  carry their NAICS code). Default ~0.13 (NAICS 62, health care and social assistance,
     *  ~14% of US employment). Only used when the medical-workers model is active. */
    amrex::Real m_med_workers_prop = 0.13_rt;

    /*! Number of medical workers by community - total and active */
    MFPtr m_num_medworkers;

    /*! Bed-supply and patient-routing data for the medical-workers model (HHS hospital placement).
     *  Held behind a pointer/forward declaration so its implementation -- and its CUDA device code --
     *  is not compiled into the AgentContainer translation unit. Null when the model is off. */
    std::unique_ptr<HospitalData> m_hosp_obj;

    /*! \brief queries if a given interaction type (model) is available */
    inline bool haveInteractionModel (ExaEpi::InteractionNames a_mod_name) const {
        return (m_interactions.find(a_mod_name) != m_interactions.end());
    }

    /*! \brief Add runtime SoA attributes */
    void addAttributes();
};

using AgentIterator = typename AgentContainer::ParIterType;

#endif
