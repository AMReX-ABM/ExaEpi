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
* ``agent.do_weather`` (`bool`, default ``false``)
    Set to ``1`` (or ``true``) to enable the weather-dependent transmission model.
    When enabled, ``agent.weather_filename`` and ``agent.startdate`` must also be provided.
* ``agent.weather_filename`` (`string`)
    Path to the CSV file containing weather data (temperature and humidity by county and week).
    Required when ``agent.do_weather = 1``. Example data files are provided in ``ExaEpi/data/``.
* ``agent.startdate`` (`string`)
    Start date of the simulation in ``YYYY-MM-DD`` format (e.g. ``2020-01-01``).
    Used to align the weather data with the simulation timeline.
    Required when ``agent.do_weather = 1``.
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
    Fraction of agents that comply with shelter-in-place order.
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
* ``agent.max_box_size`` (`integer`, default ``16``)
    This option sets the maximum box size used for MPI domain decomposition.
* ``diag.output_filename`` (`string`, default ``output.dat`` for a single disease,
    ``diag.output_[disease name].dat`` for multiple diseases)
    Filename for the output data; the number of list elements must be the same as ``agent.number_of_diseases``.
    The default is ``output.dat`` for ``agent.number_of_diseases = 1`` and ``output_[disease name].dat``
    for ``agent.number_of_diseases > 1``, where ``[disease name]`` is from the list of names specified
    in ``agent.disease_names`` (or the default values).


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

The following inputs configure the weather-dependent transmission model.  These parameters are only
used when ``agent.do_weather = 1``.  The model computes a weather-based scale factor for the
transmission probability as a function of near-surface air temperature :math:`T` (°C) and absolute
humidity :math:`AH` (g/m³):

.. math::

   p(T,AH) = \min\left(1,\; p_max \exp(-beta_AH (AH - AH_{ref}) - alpha_T \max(0,T - T_0))\right)

* ``weather_transmission.p_max`` (`float`, default ``1.0``)
    Maximum transmission scale factor (dimensionless).  The scale factor is multiplied by the
    baseline transmission probability ``disease.p_trans`` to give the effective transmission
    probability, and the result is clamped to 1.  With ``p_max = 1`` the scale factor equals 1
    at/below ``AH_ref`` (and ``T <= T0``), so the calibrated baseline ``disease.p_trans`` is
    recovered during flu-season conditions; warmer/more humid conditions reduce it.
* ``weather_transmission.beta_AH`` (`float`, default ``0.18``)
    Absolute-humidity sensitivity coefficient in units of m³/g.  Larger values cause transmission
    to decrease more rapidly as humidity increases.
* ``weather_transmission.T0`` (`float`, default ``5.0``)
    Temperature threshold in °C above which the temperature penalty is applied.  Below this
    temperature the model applies no temperature-dependent reduction.
* ``weather_transmission.alpha_T`` (`float`, default ``0.015``)
    Temperature sensitivity coefficient in units of °C⁻¹.  Larger values cause transmission
    to decrease more rapidly above ``T0``.
* ``weather_transmission.AH_ref`` (`float`, default ``6.0``)
    Reference absolute humidity in g/m³ at which the (unclamped) scale factor equals ``p_max``.
    Choose it near the flu-season absolute humidity so that the calibrated ``disease.p_trans`` is
    preserved during the epidemic season rather than being suppressed everywhere.  Set to ``0.0``
    to recover the un-normalised ``AH = 0`` reference.

In addition to the ExaEpi inputs, there are also a number of runtime options that can be configured for AMReX itself.
Please see <https://amrex-codes.github.io/amrex/docs_html/GPU.html#inputs-parameters>`__ for more information on these options.



