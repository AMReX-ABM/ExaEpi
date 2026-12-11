Input Data
##########

ExaEpi reads its input data from the ``data/`` directory in the repository. This
page lists the datasets and describes the hospital-capacity data in full.

Directory layout
================

- ``data/CensusData/`` -- census initialization input: demographic files
  ``<region>.dat`` (``CA.dat``, ``MA.dat``, ``US.dat``, ...), worker-flow files
  ``<region>-wf.bin`` and airport files ``*_airports.dat``, for Census 2000
  tracts (``NM_TX_2010.dat`` too). Each demographic file lists,
  per unit (a census tract), the population, number of day-workers, county FIPS,
  census tract number, and age/household breakdowns. Communities of ~2000 people
  are created within each unit.
- ``data/CaseData/`` -- initial-case seed files (``*.cases``), keyed by county
  FIPS, used to seed infections.
- ``data/EducationData/`` -- school assignment data (e.g.
  ``schools_with_geoids.csv.gz``).
- ``data/UrbanPop/`` -- UrbanPop synthetic-population binaries for UrbanPop
  initialization (which carries NAICS industry codes natively).
- ``data/HospitalData/`` -- staffed hospital bed supply per county or tract for
  the medical-workers / hospital model (documented below).
- ``data/CA_2000_Census_Tracts/``, ``data/San_Francisco_Bay_Region_2000_Census_Tracts/``,
  ``data/US_2000_Counties/`` -- Census 2000 TIGER/Line shapefiles, matching the
  census files; used by the plotting utilities and to place hospitals in tracts.
  ``data/CA_2020_Census_Tracts/``, ``data/CA_2020_Counties/`` and
  ``data/San_Francisco_Bay_Region_2020_Census_Tracts/`` hold 2020 shapefiles.
- ``data/<region>_CY<NN>AirTraffic.dat`` -- air-traffic matrices for the travel
  model.
- ``data/weatherData_*.csv`` -- weather data (``agent.weather_filename``).

Hospital-capacity data
======================

The medical-workers / hospital model can set each community's staffed-bed supply
from real hospital data instead of a uniform per-capita density. The data lives in
``data/HospitalData/`` as small whitespace-delimited ``.dat`` files, one per region
and year, and is built from public sources by
``utilities/build_hospital_data.py``. See ``data/HospitalData/README.md`` for a
quickstart.

Sources
-------

- **HHS "COVID-19 Reported Patient Impact and Hospital Capacity by Facility"**
  (HealthData.gov dataset ``anag-cw7u``): facility-level **staffed** and **ICU**
  beds reported weekly (2019-2024), so the bed supply can be tied to a specific
  year. This is the default source (``--source hhs``).
- **HIFLD "Hospitals"** (``--source hifld``) -- read from a local CSV
  (``--hifld-csv``). HHS also supplies hospital locations (its
  ``geocoded_hospital_address`` point), so HIFLD is not needed for tract-level
  placement.

With ``--source hhs`` every facility that reports staffed beds for the chosen week
is kept. With ``--source hifld`` only open acute-care facilities are kept
(``STATUS = OPEN`` and ``TYPE`` in ``GENERAL ACUTE CARE`` or ``CRITICAL ACCESS``,
set by ``--types``).

File format
-----------

Each file has ``#``-comment provenance lines, a record count, then one row per
geography::

    # provenance ...
    <N>
    FIPS  beds  icu_beds  n_hospitals                               (county level)
    FIPS  TRACT  beds  icu_beds  n_hospitals  hosp_FIPS  hosp_TRACT (tract level)

- ``FIPS`` is the integer county FIPS (e.g. ``6037`` for Los Angeles County),
  matching the FIPS in the demographic ``.dat`` files. ``TRACT`` is
  ``int(TRACTCE)`` (e.g. ``400`` for tract ``000400``).
- ``beds`` is the number of staffed inpatient beds (HHS
  ``inpatient_beds_7_day_avg``); ``icu_beds`` is staffed adult ICU beds.
- ``hosp_FIPS`` / ``hosp_TRACT`` (tract level) is the hospital tract that this
  tract's patients are routed to -- itself if it has a hospital, otherwise the
  nearest one.

ExaEpi reads a file as county level when a comment line contains
``level=county`` (written by the script) and as tract level otherwise. It uses
``beds`` and, at tract level, ``hosp_FIPS`` and ``hosp_TRACT``; ``icu_beds``,
``n_hospitals`` and the record count are not used.

The tracts of a tract-level file must be those of the census file. The census
files use Census 2000 tracts (``NM_TX_2010.dat`` too), and the beds of a
hospital in a tract that the census file does not have are not placed. The
tract-level files are built on Census 2000 tracts: each places all of its beds
in tracts of its census file and lists every census tract of the counties it
covers. The ``NM`` files cover the New Mexico and Texas counties of
``NM_TX_2010.dat``; its one Arizona tract is in neither file and has no beds.

Generating the data
-------------------

Install the dependencies and run the script (from ``data/HospitalData/``)::

    pip install -r ../../utilities/requirements-hospital-data.txt

    # County-level staffed beds from HHS, tied to a reporting week
    ../../utilities/build_hospital_data.py --state CA --year 2020 --source hhs \
        --download --hhs-week 2020-09-27 --out CA_hospitals_2020.dat

    # Tract-level placement and routing, on the tracts of the census file
    SHAPE_RESTORE_SHX=YES ../../utilities/build_hospital_data.py --state CA \
        --year 2020 --source hhs --download --hhs-week 2020-09-27 --level tract \
        --tract-shapefile ../CA_2000_Census_Tracts/tl_2000_06_tract.shp \
        --out CA_hospitals_tract_2020.dat

``--state US`` builds the whole country; ``--counties <FIPS ...>`` restricts the
output to a list of counties. Tract level needs a tract shapefile of the census
file's vintage (``../CA_2000_Census_Tracts/tl_2000_06_tract.shp`` for ``CA.dat``,
``../San_Francisco_Bay_Region_2000_Census_Tracts/region_2000_censustract.shp`` for
``BayArea.dat``, and for ``MA.dat``, ``NM_TX_2010.dat`` and ``US.dat`` the Census
2000 tracts of the TIGER/Line 2010 release, one file
``tl_2010_<state FIPS>_tract00.zip`` per state from
https://www2.census.gov/geo/tiger/TIGER2010/TRACT/2000/, merged for more than
one state) and ``geopandas``, ``shapely`` and ``scipy``;
``SHAPE_RESTORE_SHX=YES`` lets GDAL rebuild a missing ``.shx`` index.
``data/HospitalData/README.md`` gives the command for each file. ``--year``
only labels the output; ``--hhs-week`` selects one reporting week, and without it
each facility's beds are averaged over the weeks.

Using the data in ExaEpi
-------------------------

Enable the medical-workers model and point it at a file (census initialization
only)::

    agent.model_medical_workers = true
    hospital_model.use_HHS_data = true
    hospital_model.hospital_data_file = data/HospitalData/CA_hospitals_2020.dat

The model uses the data according to its granularity:

- **County-level** data sets each community's bed supply to its county's bed
  supply, apportioned by population; patients are treated in their home
  community. Communities of a county that is not in the file have no beds.
- **Tract-level** data puts the beds of each hospital tract in the first community
  of that tract. Patients go to the hospital tract assigned to their home tract
  (``hosp_FIPS``, ``hosp_TRACT``) and medical workers to the one assigned to their
  work tract, so that the beds, staff and patients of a catchment meet in one
  community. A census tract that is not in the file keeps its patients and
  medical workers and has no beds.

See :doc:`how_to_run` for the full list of ``hospital_model.*`` input parameters.
