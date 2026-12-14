# UrbanPop populations for ExaEpi

The `.bin` files in this directory are ExaEpi synthetic populations derived from the UrbanPop 2019
baseline population:

> Tuccillo, J. and Gaboardi, J. (2026). *UrbanPop 2019 Baseline Population* (Version 1.0.0)
> [Data set]. Zenodo. https://zenodo.org/records/19712630. DOI: 10.83319/dataset/4240-ea92.
> Licensed under CC BY 4.0.

Please credit that release, and the UrbanPop framework, when using these files:

> Tuccillo, J., Stewart, R., Rose, A., Trombley, N., Moehl, J., Nagle, N. and Bhaduri, B. (2023).
> UrbanPop: A spatial microsimulation framework for exploring demographic influences on human
> dynamics. *Applied Geography* 151: 102844. https://doi.org/10.1016/j.apgeog.2022.102844

The UrbanPop release gives each state's agents, households and their characteristics, one file per
county. To make an ExaEpi population, `utilities/UrbanPop-scripts/upop_to_exaepi.py` adds what
ExaEpi needs on top of that: it assigns agents to communities (block groups), neighborhoods and
household clusters, places workers in workplaces and workgroups using LODES commute flows and
County Business Patterns establishment sizes, and places students and school staff in schools and
classes from NCES and HIFLD school data.

## Files

The files are stored with Git LFS (`git lfs pull` to fetch them).

| File | State | Worker placement |
|---|---|---|
| `urbanpop_ca_ctpp.bin` | California | LODES flows reweighted to match the CTPP commute distances |
| `urbanpop_nm_ctpp.bin` | New Mexico | LODES flows reweighted to match the CTPP commute distances |
| `urbanpop_ca.bin` | California | LODES flows, with a distance decay calibrated to LODES |
| `urbanpop_nm.bin` | New Mexico | LODES flows, with a distance decay calibrated to LODES |

The `_ctpp` files are the populations used in the comparison with Epicast.

## Rebuilding

`utilities/UrbanPop-scripts/README.md` describes `upop_to_exaepi.py`, its options, and the scripts
that produce the tables it reads. The `ca.cfg` and `nm.cfg` configuration files in this directory
give the inputs and random seed used for `urbanpop_ca.bin` and `urbanpop_nm.bin`.
