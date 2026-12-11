/*! @file NAICS.H
 *  \brief NAICS industry codes of agents (#IntIdx::naics)

    Census and UrbanPop initialization both store an index into UrbanPop::naics_descriptions
    (UrbanPopAgentStruct.H), or -1 for agents without a job. The census data carry no industry
    codes: census workers have index 0, and with agent.model_medical_workers the census medical
    workers have the index of 622 (hospitals). */

#pragma once

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>

#include "UrbanPopData.H"

namespace NAICSCodes {
/*! index of census workers */
constexpr int census_worker = 0;
/*! index of 622 (hospitals), the code of census medical workers */
constexpr int hospitals = UrbanPop::NAICS::_622;

/*! \brief Whether a NAICS index is health care, 621-6244 (the medical workers of agent.model_medical_workers) */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool isHealthCare (const int a_naics) noexcept {
    return (a_naics >= UrbanPop::NAICS::_621) && (a_naics <= UrbanPop::NAICS::_6244);
}
} // namespace NAICSCodes
