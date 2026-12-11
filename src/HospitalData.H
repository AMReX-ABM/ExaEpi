/*! @file HospitalData.H
    \brief #HospitalData class definition

    Staffed-bed supply of each community and, with tract-level HHS data, the hospital to which
    each community's patients and medical workers go (medical-workers model).
*/

#ifndef HOSPITALDATA_H_
#define HOSPITALDATA_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_iMultiFab.H>

#include <string>
#include <vector>

class AgentContainer;
struct DemographicData;

/*! \brief Bed-supply and patient-routing data for the medical-workers / hospital-capacity model. */
class HospitalData {
  public:
    /*! \brief Default constructor */
    HospitalData() = default;

    /*! \brief Destructor */
    ~HospitalData();

    /*! \brief Records the staffed-bed supply of each community (HospMod::bed_supply of a_hosp_data)
     *  and, with tract-level data, the hospital of each community. Called once, before the time loop. */
    void initialize(AgentContainer& a_pc, amrex::MultiFab& a_hosp_data, const amrex::iMultiFab* a_fips_mf,
                    const DemographicData* a_demo, amrex::Real a_beds_per_1000, bool a_use_hhs_data,
                    const std::string& a_hospital_data_file);

    /*! \brief Sends each hospitalized agent to the hospital of its community; with patient transfer, a
     *  just-admitted agent of an over-capacity hospital goes to the lowest-load hospital of the county */
    void rerouteHospitalized(AgentContainer& a_pc, const amrex::MultiFab& a_hosp_data, int a_iter);

    /*! \brief Whether hospitalized agents are routed to hospitals (tract-level data) */
    bool tractRouting () const { return m_tract_routing; }

    // helpers of rerouteHospitalized, public for their device lambdas

    /*! Records, per hospital, where its just-admitted patients go: the hospital itself, or the
     *  lowest-load hospital of its county when it is over capacity */
    void computeTransferTargets(const amrex::MultiFab& a_hosp_data);

    /*! Appends the day's patient transfers to the transfer log */
    void writeTransferLog(int a_iter);

  private:
    /*! Hospital of each community: cell i, j and the hospital index (-1 for none) */
    amrex::iMultiFab m_assignment;

    /*! Whether hospitalized agents are routed to hospitals (tract-level data) */
    bool m_tract_routing = false;

    /*! Whether to transfer just-admitted patients of over-capacity hospitals within the county */
    bool m_patient_transfer = false;

    /*! Hospital tables, identical on every rank; a hospital is a tract with beds */
    int m_nhosp = 0;                              /*!< number of hospitals */
    amrex::Gpu::DeviceVector<int> m_hosp_i_d;     /*!< hospital cell i, per hospital */
    amrex::Gpu::DeviceVector<int> m_hosp_j_d;     /*!< hospital cell j, per hospital */
    std::vector<int> m_hosp_i_h, m_hosp_j_h;      /*!< host copies of the hospital cells */
    std::vector<int> m_hosp_county;               /*!< county FIPS, per hospital */
    std::vector<int> m_hosp_tract;                /*!< census tract, per hospital (for the transfer log) */
    std::vector<std::vector<int>> m_county_hosps; /*!< hospital indices grouped by county */
    std::vector<int> m_hosp_county_slot;          /*!< index into m_county_hosps, per hospital */

    /*! Per-hospital routing target cell for the current day (filled by computeTransferTargets). */
    amrex::Gpu::DeviceVector<int> m_transfer_i_d;
    amrex::Gpu::DeviceVector<int> m_transfer_j_d; /*!< routing target cell j, per hospital */

    /*! Transfer log (hospital_model.transfer_output_file) */
    bool m_write_transfers = false;
    std::string m_transfer_file;                      /*!< transfer log file name */
    std::vector<int> m_transfer_target;               /*!< per-hospital routing target index, current day */
    amrex::Gpu::DeviceVector<int> m_transfer_count_d; /*!< per-source-hospital transfer count, current day */
};

#endif
