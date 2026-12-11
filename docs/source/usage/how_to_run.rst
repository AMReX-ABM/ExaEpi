.. _usage_run:

Run ExaEpi
==========

In order to run a new simulation:

#. create a **new directory**, where the simulation will be run
#. make sure the ExaEpi **executable** is either copied into this directory or in your ``PATH`` `environment variable <https://en.wikipedia.org/wiki/PATH_(variable)>`__
#. add an **inputs file** and on :ref:`HPC systems <install-hpc>` a **submission script** to the directory
#. run

.. code-block:: bash

   cd <run_directory>

   # run with an inputs file:
   mpirun -np <n_ranks> ./agent <input_file>

On an :ref:`HPC system <install-hpc>`, you would instead submit the :ref:`job script <install-hpc>` at this point, e.g. ``sbatch <submission_script>`` (SLURM on Cori/NERSC) or ``bsub <submission_script>`` (LSF on Summit/OLCF).

Inputs Parameters
=================

Runtime parameters are specified in an `inputs` file, which is required to run ExaEpi.
Example `inputs` files can be bound at `ExaEpi/examples/`. The file `inputs.default` lists all of the settings,
set to the default values where appropriate. Below, we document the runtime parameters that can be set in the inputs file.

The following are inputs for the overall simulation:

* ``agent.number_of_diseases`` (`integer`, default ``1``)
    The number of diseases to track.
* ``agent.disease_names`` (`list of strings`, default ``default00``)
    Names of the diseases; the size of the vector must be the same as ``agent.number_of_diseases``.
    If unspecified, the disease names are set as ``default00``, ``default01``, ``...``.
* ``agent.ic_type`` (`string`, default ``"census"``)
    Can be either ``census`` or ``urbanpop``.
    If ``census``, initial conditions will be read from the provided census data file.
    If ``urbanpop``, initial conditions will be read from the provided UrbanPop data files.
* ``agent.census_filename`` (`string`)
    The path to the ``*.dat`` file containing the census data used to set initial conditions.
    Must be provided if ``ic_type = census``. Examples of these data files are provided
    in ``ExaEpi/data/CensusData``.
* ``agent.workerflow_filename`` (`string`)
    The path to the ``*.bin`` file containing worker flow information.
    Must be provided if ``ic_type = census``. Examples of these data files are provided
    in ``ExaEpi/data/CensusData``.
* ``agent.nborhood_size`` (`int`, default ``500``)
    Size of neighborhood for home and work communities.
* ``agent.workgroup_size`` (`int`, default ``20``)
    Size of workgroups for work communities.
* ``agent.urbanpop_filename`` (`string`)
    The path to the ``*.csv`` and ``*.idx`` files containing the UrbanPop data used to set initial conditions. For each input
    there should be two files, one with a ``.csv`` extension, and one with a ``.idx`` extension, both with the same name.
    Do not specify the extension in this parameter.
    Must be provided if ``ic_type = urbanpop``. Examples of these data files are provided in ``ExaEpi/data/UrbanPop``.
* ``agent.airports_filename`` (`string`)
    The path to the ``*.dat`` file containing available airports and the counties they serve. Currently this is implemented
    only for ``ic_type = census``.
* ``agent.air_traffic_filename`` (`string`)
    The path to the ``*.dat`` file containing passenger flows among airports. Currently this is implemented
    only for ``ic_type = census``.
* ``agent.nsteps`` (`integer`, default ``1``)
    The number of days to simulate.
* ``agent.plot_int`` (`integer`, default ``-1``)
    The number of time steps between successive plot file writes. Set to -1 to disable writing.
* ``agent.check_int`` (`integer`, default ``-1``)
    The number of time steps between successive checkfile writes. Set to -1 to disable writing.
* ``agent.random_travel_int`` (`integer`, default ``-1``)
    The number of time steps between random long distance travel events. Set to -1 to disable all random travel.
* ``agent.random_travel_prob`` (`float`, default ``0.0001``)
    Probability of an agent engaging in random travel in each event.
* ``agent.air_travel_int`` (`integer`, default ``-1``)
    The number of time steps between air travel events. Set to -1 to disable all air travel events. Currently this is implemented
    only for ``ic_type = census``.
* ``agent.aggregated_diag_int`` (`integer`, default ``-1``)
    The number of time steps between writing aggregated data, for example wastewater data. Set to -1 to disable writing.
* ``agent.aggregated_diag_prefix`` (`string`, default ``cases``)
    Prefix to use when writing aggregated data. For example, if this is set to `cases`, the
    aggregated data files will be named `cases000010`, etc.
* ``agent.restart`` (`string`)
    Name of the checkpoint file to restart from. If not present, the simulation will run from the beginning.
* ``agent.seed`` (`long integer`, default ``0``)
    Use this to specify the random seed to use for the run.
* ``agent.shelter_start`` (`integer`, default ``-1``)
    Day on which to start shelter-in-place. Disabled when set to -1.
* ``agent.shelter_length`` (`integer`, default ``0``)
    Number of days shelter-in-place is in effect.
* ``agent.shelter_compliance`` (`float`, default ``0.95``)
    Fraction of agents that comply with shelter-in-place order. An agent that recovers or leaves the
    hospital while the order is in force complies again with this probability. With
    ``agent.model_medical_workers = true``, medical workers do not shelter in place.
* ``agent.school_closure_start`` (`integer`, default ``-1``)
    Day on which to close all schools and daycares. Disabled when set to -1. While closed, every agent
    with a school (students and educators) has no school interactions, educators have no work interactions,
    and these agents use the school-closure transmission rates set by ``disease.child_compliance`` and
    ``disease.child_hh_closure``.
* ``agent.school_closure_length`` (`integer`, default ``0``)
    Number of days schools remain closed.
* ``agent.symptomatic_withdraw_compliance_0`` (`float`, default: ``0.3 0.3 0.3 0.3 0.3 0.3``)
    Compliance rate for agents withdrawing on day 0 when they have symptoms, per age groups u5, 6-17, 18-29, 30-49, 50-64, 64+.
    Should be 0.0 to 1.0. Set it to 0 if not using withdrawal.
* ``agent.symptomatic_withdraw_compliance_1`` (`float`, default: ``0.8 0.6 0.5 0.5 0.5 0.5``)
    Compliance rate for agents withdrawing on day 1 when they have symptoms, per age groups u5, 6-17, 18-29, 30-49, 50-64, 64+.
    Should be 0.0 to 1.0. Set it to 0 if not using withdrawal.
* ``agent.symptomatic_withdraw_compliance_2`` (`float`, default: ``0.9 0.8 0.7 0.7 0.7 0.7``)
    Compliance rate for agents withdrawing on day 2 when they have symptoms, per age groups u5, 6-17, 18-29, 30-49, 50-64, 64+.
    Should be 0.0 to 1.0. Set it to 0 if not using withdrawal.
* ``disease.child_compliance`` (`float`, default ``0.5``)
    Compliance rate for children when schools are closed. This reduces the probability of transmission within
    neighborhood clusters, neighborhoods and communities.
* ``disease.child_hh_closure`` (`float`, default ``2``)
    Factor for increasing transmission by children within households when schools are closed.
* ``agent.student_teacher_ratio`` (`list of int`, default: ``0 15 15 15 15 15``)
    This option sets the desired student-teacher ratio for school levels (none, college, high, middle, elementary, daycare).
    The first entry is ignored and should always be set to 0. This option is only used with ``ic_type = census``.
* ``agent.model_medical_workers`` (`bool`, default ``false``)
    Model medical workers and capacity-limited hospital care. With ``false``, medical workers are
    ordinary workers, hospitals have no capacity limit and no in-hospital transmission, and
    hospitalized agents die with the baseline probabilities. With ``true``, medical workers interact
    at their hospital instead of at work, set the hospital capacity (see the ``hospital_model`` inputs
    below), do not shelter in place, and are subject to in-hospital transmission; the death probability
    of hospitalized agents rises with the hospital load. ``examples/inputs_medical_workers.bay`` runs
    the Bay Area with the model and tract-level hospital data.
* ``agent.med_workers_proportion`` (`float`, default ``0.13``)
    Proportion of the workers aged 18 to 64 of each work community that become medical workers
    (census initialization only). Used only with ``agent.model_medical_workers = true``. The default
    corresponds to NAICS 62 (health care and social assistance, about 14% of US employment). Census
    and UrbanPop agents use the NAICS codes of UrbanPop: the medical workers are the agents with a code
    from 621 to 6244. Census medical workers get code 622 (hospitals); the census data carry no
    industry, so all other census workers share NAICS index 0.
* ``agent.max_box_size`` (`integer`, default ``16``)
    This option sets the maximum box size used for MPI domain decomposition.
* ``diag.output_filename`` (`string`, default ``output.dat`` for a single disease,
    ``diag.output_[disease name].dat`` for multiple diseases)
    Filename for the output data; the number of list elements must be the same as ``agent.number_of_diseases``.
    The default is ``output.dat`` for ``agent.number_of_diseases = 1`` and ``output_[disease name].dat``
    for ``agent.number_of_diseases > 1``, where ``[disease name]`` is from the list of names specified
    in ``agent.disease_names`` (or the default values). With more than one disease, an agent
    hospitalized for several diseases is counted at its highest level (hospital, ICU, ventilator).


The following inputs specify the disease parameters:


* ``disease.initial_case_type`` (`string`, default ``random``)
    The size of the list must be the same as ``agent.number_of_diseases``. The value can be ``random`` or ``file``.
    If ``random``, then ``disease.num_initial_cases`` must be set. If ``file``, then ``disease.case_filename`` must be set.
* ``disease.case_filename`` (`string`)
    The path to the ``*.cases`` file containing the initial case data for a single disease.
    Must be provided if ``initial_case_type`` is ``"file"``.
    Examples of these data files are provided in ``ExaEpi/data/CaseData``.
* ``disease.num_initial_cases`` (`int`, default ``0``)
    The number of initial cases to seed for a single disease. Must be provided if
    ``initial_case_type`` is ``"random"``. It can be set to 0 for no cases.
* ``disease.p_trans`` (`float`, default ``0.2``)
    Probability of transmission given contact. There must be one entry for each disease strain.
* ``disease.p_asymp`` (`float`, default ``0.4``)
    The fraction of cases that are asymptomatic. There must be one entry for each disease strain.
* ``disease.asymp_relative_inf`` (`float`, default ``0.75``)
    The relative infectiousness of asymptomatic individuals, from 0 to 1. There must be one entry for each disease strain.
* ``disease.vac_eff`` (`float`, default ``0``)
    The vaccine efficacy - the probability of transmission will be multiplied by one minus this factor.
    `Vaccination is not yet implemented, so this factor must be left at 0`.
* ``disease.immune_length_alpha`` (`float`, default ``540.0``)
    Alpha parameter for the immunity length Gamma distribution. The immunity length is the length of time in days that agents
    are immune to the disease after recovering from it. For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.immune_length_beta`` (`float`, default ``0.33``)
    Beta parameter for the immunity length Gamma distribution. The immunity length is the length of time in days that agents
    are immune to the disease after recovering from it. For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.latent_length_alpha`` (`float`, default ``9.0``)
    Alpha parameter for the latent length Gamma distribution. The latent length is the length of time in days until agents become infectious after exposure.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.latent_length_beta`` (`float`, default ``0.33``)
    Beta parameter for the latent length Gamma distribution. The latent length is the length of time in days until agents become infectious after exposure.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.infectious_length_alpha`` (`float`, default ``36.0``)
    Alpha parameter for the infectious length Gamma distribution. The infectious length is the length of time in days that agents are infectious.
    This counter starts once the latent phase is over.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.infectious_length_beta`` (`float`, default ``0.17``)
    Beta parameter for the infectious length Gamma distribution. The infectious length is the length of time in days that agents are infectious.
    This counter starts once the latent phase is over.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.incubation_length_alpha`` (`float`, default ``25.0``)
    Alpha parameter for the incubation length Gamma distribution. The incubation length is the length of time in days after exposure until agents develop symptoms.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.incubation_length_beta`` (`float`, default ``0.2``)
    Beta parameter for the incubation length Gamma distribution. The incubation length is the length of time in days after exposure until agents develop symptoms.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.hospital_delay_length_alpha`` (`float`, default ``1.0``)
    Alpha parameter for the hospital_delay length Gamma distribution. The hospital_delay length is the length of time in days after agents develop symptoms that they seek treatment.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.hospital_delay_length_beta`` (`float`, default ``1.0``)
    Beta parameter for the hospital_delay length Gamma distribution. The hospital_delay length is the length of time in days after agents develop symptoms that they seek treatment.
    For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
* ``disease.hospital_stay_type`` (`string`, either ``constant`` or ``random``, default ``constant``)
    If ``constant``, all the agents in an age group will be in the hospital for a fixed number of days.
    This number is set by the `disease.hospitalization_days` parameter.
    If ``random``, the agents will draw a number of days from a Gamma distribution, with the parameters
    of that distribution depending on age. These parameters are set by ``disease.hospitalization_days_alpha``
    and ``disease.hospitalization_days_beta``.
* ``disease.hospitalization_days`` (`list of float`, default ``3.0 8.0 7.0``)
    Number of hospitalization days for age groups: under 50, 50-64, 65 and over.
    This parameter is only used if ``disease.hospital_stay_type`` is ``constant``.
* ``disease.hospitalization_days_alpha`` (`list of float`, default ``1.33333333 0.5 0.57142857``)
    Alpha parameter for gamma distribution for hospital stay length. The age groups
    are: under 50, 50-64, 65 and over. For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
    This parameter is only used if ``disease.hospital_stay_type`` is ``random``.
* ``disease.hospitalization_days_beta`` (`list of float`, default ``1.5 4.0 3.5``)
    Beta parameter for gamma distribution for hospital stay length. The age groups
    are: under 50, 50-64, 65 and over. For a Gamma distribution, the mean is alpha*beta and the variance is alpha*beta^2.
    This parameter is only used if ``disease.hospital_stay_type`` is ``random``.
* ``disease.xmit_work`` (`float`, default ``0.0575``)
    Transmission probability within a workgroup.
* ``disease.xmit_hosp_d2d`` (`float`, default ``0.00575``)
    Transmission probability between medical workers of the same hospital workgroup.
* ``disease.xmit_hosp_p2d`` (`float`, default ``0.00575``)
    Transmission probability from a patient to a medical worker in the same hospital.
* ``disease.xmit_hosp_d2p`` (`float`, default ``0.00575``)
    Transmission probability from a medical worker to a patient in the same hospital.
* ``disease.xmit_hosp_p2p`` (`float`, default ``0.01725``)
    Transmission probability between patients in the same hospital. The four defaults are 0.1, 0.1,
    0.1 and 0.3 times the default ``disease.xmit_work``; they do not change with ``disease.xmit_work``
    or ``disease.p_trans``. Used only with ``agent.model_medical_workers = true``.
* ``disease.xmit_comm`` (`list of float`, default ``0.000018125 0.000054375 0.000145 0.000145 0.000145 0.0002175``)
    Transmission probabilities at the community level, for both work and home locations,
    given the age group of the susceptible agent (0-4, 5-17, 18-29, 30-49, 50-64).
* ``disease.xmit_hood`` (`list of float`, default ``0.0000725 0.0002175 0.00058 0.00058 0.00058 0.00087``)
    Transmission probabilities at the neighborhood level, for both work and home locations,
    given the age group of the susceptible agent (0-4, 5-17, 18-29, 30-49, 50-64)
* ``disease.xmit_hh_adult`` (`list of float`, default ``0.3 0.3 0.4 0.4 0.4 0.4``)
    Transmission probabilities at the household level, where the infectious agent is an adult,
    given the age group of the susceptible agent (0-4, 5-17, 18-29, 30-49, 50-64).
* ``disease.xmit_hh_child`` (`list of float`, default ``0.6 0.6 0.3 0.3 0.3 0.3``)
    Transmission probabilities at the household level, where the infectious agent is a child,
    given the age group of the susceptible agent (0-4, 5-17, 18-29, 30-49, 50-64).
* ``disease.xmit_nc_adult`` (`list of float`, default ``0.04 0.04 0.05 0.05 0.05 0.05``)
    Transmission probabilities at the neighborhood cluster level in the home location, where the infectious agent is an adult,
    given the age group of the susceptible agent (0-4, 5-17, 18-29, 30-49, 50-64).
* ``disease.xmit_nc_child`` (`list of float`, default ``0.075 0.075 0.04 0.04 0.04 0.04``)
    Transmission probabilities at the neighborhood cluster level in the home location, where the infectious agent is a child,
    given the age group of the susceptible agent (0-4, 5-17, 18-29, 30-49, 50-64).
* ``disease.xmit_school`` (`list of float`, default ``0 0.0315 0.0315 0.0375 0.0435 0.15``)
    Transmission probabilities within schools, where both the infectious and susceptible agents are children, given the
    school level (none, college, high, middle, elementary, daycare). The first entry is ignored and should always be set to 0.
* ``disease.xmit_school_a2c`` (`list of float`, default ``0 0.0315 0.0315 0.0375 0.0435 0.15``)
    Transmission probabilities within schools, where the infectious agent is an adult and the susceptible agent
    is a child, given the chool level (none, college, high, middle, elementary, daycare).
    The first entry is ignored and should always be set to 0.
* ``disease.xmit_school_c2a`` (`list of float`, default ``0 0.0315 0.0315 0.0375 0.0435 0.15``)
    Transmission probabilities within schools, where the infectious agent is a child and the susceptible agent
    is an adult, given the chool level (none, college, high, middle, elementary, daycare).
    The first entry is ignored and should always be set to 0.
* ``disease.CHR`` (`list of float`, default ``0.0104 0.0104 0.070 0.28 0.28 1.0``)
    Probability of hospitalization when disease symptoms first appear,
    for age groups: 0-4, 5-17, 18-29, 30-49, 50-64, 65 and over.
* ``disease.CIC`` (`list of float`, default ``0.24 0.24 0.24 0.36 0.36 0.35``)
    Probability of moving from hospitalization to ICU when symptoms first appear,
    for age groups: 0-4, 5-17, 18-29, 30-49, 50-64, 65 and over.
* ``disease.CVE`` (`list of float`, default ``0.12 0.12 0.12 0.22 0.22 0.22``)
    Probability of being placed on a ventilator when already in ICU, when symptoms first appear,
    for age groups: 0-4, 5-17, 18-29, 30-49, 50-64, 65 and over.
* ``disease.hospCVF`` (`list of float`, default ``0 0 0 0 0 0``)
    Probability of death when in hospital, for age groups: 0-4, 5-17, 18-29, 30-49, 50-64, 65 and over.
* ``disease.icuCVF`` (`list of float`, default ``0 0 0 0 0 0.26``)
    Probability of death when in hospital, in the ICU, for age groups: 0-4, 5-17, 18-29, 30-49, 50-64, 65 and over.
* ``disease.ventCVF`` (`list of float`, default ``0.20 0.20 0.20 0.45 0.45 1.0``)
    Probability of death when in hospital, on ventilator, for age groups: 0-4, 5-17, 18-29, 30-49, 50-64, 65 and over.

The following inputs specify the disease-coupling parameters. They are valid only when simulating more than one disease
(i.e., ``agent.number_of_diseases > 1``.

* ``disease_coupling.coimmunity_matrix`` (matrix of `float`, default identity matrix)
    Co-immunity matrix: co-immunity is the immunity that an agent has against a disease due to past infection with other
    disease(s). The number of rows and columns of this matrix must be the same as the number of diseases
    (``agent.number_of_diseases``).
* ``disease_coupling.cosusceptibility_matrix`` (matrix of `float`, default full matrix of ``1.0``)
    Co-susceptibility matrix: co-susceptibility is the factor why which an agent is more susceptible to a disease due to
    current infection with other disease(s). The number of rows and columns of this matrix must be the same as the number
    of diseases (``agent.number_of_diseases``).

`Note`: for ``agent.number_of_diseases > 1``, the disease parameters that are common
to all the diseases can be specified as above. Any parameter that is `different for a specific disease`
can be specified as follows:

* ``disease_[disease name].[key] = [value]``

where ``[disease name]`` is any of the names specified in ``agent.disease_names`` (or the
default value), and ``[key]`` is any of the parameters listed above.

The following inputs specify parameters for the hospital model. They are used only with
``agent.model_medical_workers = true``.

* ``hospital_model.staffed_beds_per_1000`` (`float`, default ``2.4``)
    Staffed hospital beds per 1000 population at full workforce strength. Sets each community's
    bed supply (``bed_supply = staffed_beds_per_1000/1000 x population``). The hospital capacity is
    this supply scaled by workforce availability (``capacity = bed_supply x (available_workers /
    full_strength_workers)^capacity_exponent``), so capacity falls as medical workers withdraw, are
    hospitalized, or die. A community with no medical workers has no capacity limit; one with medical
    workers but no available workers or no beds has the load ``4 x halfscore_load``. The default
    matches the US staffed-bed density (AHA).
* ``hospital_model.capacity_exponent`` (`float`, default ``1``)
    Exponent of the workforce scaling of the hospital capacity: ``capacity = bed_supply x
    (available_workers / full_strength_workers)^capacity_exponent``. The default ``1`` scales the
    capacity in proportion to the available workforce. Values below ``1`` model hospitals that absorb
    part of the absences (capacity falls more slowly than the workforce); values above ``1`` model a
    capacity that falls faster than the workforce; ``0`` fixes the capacity at the bed supply,
    independent of workforce availability. Must be non-negative.
* ``hospital_model.use_HHS_data`` (`bool`, default ``false``)
    Set each community's staffed-bed supply from hospital data (built by
    ``utilities/build_hospital_data.py`` from HHS facility data, see :doc:`data`) instead of the
    uniform ``staffed_beds_per_1000`` density. County-level data apportions each county's beds to its
    communities by population; tract-level data places the beds in the hospital tracts and routes
    patients and medical workers to them. Census initialization only; ignored with
    ``agent.ic_type = urbanpop``.
* ``hospital_model.hospital_data_file`` (`string`, default empty)
    Path to the hospital bed-supply ``.dat`` file (see ``data/HospitalData/``). Required when
    ``use_HHS_data = true``.
* ``hospital_model.score_minimum`` (`float`, default ``0.1``)
    The minimum hospital score (quality of treatment) when a hospital is overloaded (i.e., number of patients with
    respect to its capacity) to a very high degree. Must be below ``1``.
* ``hospital_model.halfscore_load`` (`float`, default ``5``)
    The excess load (load minus one) at which the hospital's score falls halfway from ``1`` to
    ``score_minimum``. The load ``L`` is the number of patients divided by the capacity. The score
    is ``1`` for ``L <= 1`` and ``1 - (1 - score_minimum) (exp(L - 1) - 1) / ((exp(halfscore_load) - 1)
    + (exp(L - 1) - 1))`` for ``L > 1``. For example, ``halfscore_load = 1.5`` with
    ``score_minimum = 0`` gives a score of ``0.5`` at a load of ``2.5``. This is the ``logistic``
    shape with ``score_steepness = 1``; ``score_shape`` selects other shapes.
* ``hospital_model.score_shape`` (`string`, ``logistic``, ``linear``, or ``saturating``, default ``logistic``)
    Shape of the score degradation above capacity. With ``x = L - 1`` and ``x_h = halfscore_load``,
    the score is ``1 - (1 - score_minimum) g(x)``, where ``g = (exp(k x) - 1) / ((exp(k x_h) - 1) +
    (exp(k x) - 1))`` for ``logistic`` (``k = score_steepness``), ``g = min(1, x / (2 x_h))`` for
    ``linear``, and ``g = 1 - 2^(-x / x_h)`` for ``saturating``. Every shape gives ``g = 1/2`` at
    ``x = x_h``. ``linear`` reaches the floor at ``x = 2 x_h``; ``saturating`` degrades faster than
    ``linear`` just above capacity.
* ``hospital_model.score_steepness`` (`float`, default ``1``)
    Steepness ``k`` of the ``logistic`` shape. The default ``1`` gives the score above; larger
    values delay the degradation and make it more abrupt around ``x = halfscore_load``. Must be
    positive.
* ``hospital_model.mortality_multiplier_max`` (`float`, default ``3``)
    Mortality multiplier at the lowest treatment quality. A hospitalized agent with treatment quality
    ``q`` dies with probability ``min(1, M x p_baseline)``, where
    ``M = 1 + (mortality_multiplier_max - 1) (1 - q) / (1 - score_minimum)`` and ``p_baseline`` is the
    load-independent death probability. ``M = 1`` for ``q = 1`` and ``M = mortality_multiplier_max``
    for ``q = score_minimum``; with ``treatment_score_type = cumulative``, ``q`` can fall below
    ``score_minimum`` and ``M`` above ``mortality_multiplier_max``.
* ``hospital_model.treatment_score_type`` (`string`, ``minimum`` or ``cumulative``, default ``minimum``)
    How an admitted agent's treatment quality ``q`` accumulates the daily hospital scores over its
    stay: ``minimum`` keeps the lowest daily score, and ``cumulative`` multiplies the daily scores.
* ``hospital_model.patient_transfer`` (`bool`, default ``true``)
    With tract-level hospital data, admit a new patient whose assigned hospital is over capacity
    (judged by the previous day's load) to the lowest-load hospital in the same county instead.
    Inert until a hospital exceeds its capacity.
* ``hospital_model.transfer_output_file`` (`string`, default empty)
    With tract-level data and ``patient_transfer = true``, write one line per day and source hospital
    with transfers: the day, the source and target county FIPS and tract, and the number of patients.
    The file is overwritten at the start of a run, including a restart.
* ``hospital_model.workgroup_size`` (`int`, default ``agent.workgroup_size``)
    Size of the workgroups into which each hospital's medical workforce is divided. The groups set
    the worker-to-worker in-hospital transmission; the capacity depends on the total available
    workforce only. Not used with county-level data, where the medical workers of each community form
    one workgroup.
* ``hospital_model.write_pltfiles`` (`bool`, default ``false``)
    Write the hospital data of each community to AMReX plotfiles ``hospital_data_<day>`` every
    ``agent.plot_int`` days (every day when ``agent.plot_int`` is not set), with the components
    ``hospital_score``, ``patient_capacity``, ``hospital_load``, ``num_patients``,
    ``num_available_frontline_medworkers``, ``baseline_frontline_medworkers`` and
    ``staffed_bed_supply``. Not written when ``agent.plot_int`` is negative.

With ``agent.model_medical_workers = true``, ExaEpi also writes ``medical_workers.dat``
(``medical_workers_[disease name].dat`` for several diseases), one line per day with the columns
``Day MW_tot MW_susc MW_newinf OW_tot OW_susc OW_newinf MW_dead OW_dead``: the numbers of medical
workers (``MW``) and other workers (``OW``) in total, susceptible, newly infected that day, and dead.

In addition to the ExaEpi inputs, there are also a number of runtime options that can be configured for AMReX itself.
Please see <https://amrex-codes.github.io/amrex/docs_html/GPU.html#inputs-parameters>`__ for more information on these options.
