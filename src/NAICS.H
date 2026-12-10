/*! @file NAICS.H
 *  \brief NAICS industry codes of agents (#IntIdx::naics)

    Census and UrbanPop initialization both store an index into UrbanPop::naics_descriptions
    (UrbanPopAgentStruct.H), or -1 for agents without a job. The census data carry no industry
    codes: census workers have index 0, and with agent.model_medical_workers the census medical
    workers have the index of 622 (hospitals). */

#pragma once

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>

namespace NAICSCodes {
/*! index of census workers */
constexpr int census_worker = 0;
/*! index of 622 (hospitals), the code of census medical workers */
constexpr int hospitals = 210;
/*! index of 621, the first code of health care and social assistance */
constexpr int health_care_first = 202;
/*! index of 6244, the last code of health care and social assistance */
constexpr int health_care_last = 217;

/*! \brief Whether a NAICS index is in health care and social assistance (the medical workers of agent.model_medical_workers) */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool isHealthCare (const int a_naics) noexcept {
    return (a_naics >= health_care_first) && (a_naics <= health_care_last);
}
} // namespace NAICSCodes
