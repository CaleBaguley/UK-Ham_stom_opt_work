from Calibration.Calibration.optimise_variable import optimise_variable
import os
import pandas as pd
import numpy as np
import sys

from matplotlib.pyplot import summer

spring_summer_only = False
summer_only = True
daylight_only = False

# allow input argument to turn off the experimental run
if(len(sys.argv) > 1):
    for arg in sys.argv[1:]:
        if(arg == "spring_summer_only=True"):
            spring_summer_only = True
        if(arg == "daylight_only=True"):
            daylight_only = True

# Setup variables
jules_executable_address = "/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe"
master_namelist_address  = os.getcwd() + "/../../namelists/namelists_profit_max/"
output_folder = os.getcwd() + "/../../outputs/optimisation/"

print(master_namelist_address)

variable_names = 'vsl_io'
variable_namelists = 'jules_pftparm'
variable_namelist_files = 'pft_params.nml'

run_id_prefix = 'profit_max_vsl_pft_optimisation'
if spring_summer_only:
    run_id_prefix = run_id_prefix + "_spring_summer"
elif summer_only:
    run_id_prefix = run_id_prefix + "_summer"
if daylight_only:
    run_id_prefix = run_id_prefix + "_daylight"

print(f"Run ID prefix: {run_id_prefix}")

observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"
observational_variable_keys = ['GPP', 'LE']
jules_out_variable_keys = ['GPP', 'Qle']

max_iter = 20
variable_initial_values = None
variable_bounds = [[17.44, 46.42]]
keep_dump_files = False
tmp_folder = None
overwrite_tmp_files = False
overwrite_output_files = False
append_to_run_info = False
save_rmse = True
save_run_time = True
minimize_method = "Nelder-Mead"
verbose = True

# Period of the year to run comparison
# [start_month, end_month)
comparison_period_months = None
if spring_summer_only:
    comparison_period_months = [4, 10]
elif summer_only:
    comparison_period_months = [6, 9]

# Period of the day to run comparison
# [start_hour, end_hour)
comparison_period_hours = None
if daylight_only:
    comparison_period_hours = [6, 18]

# Load the observational data
observation_data = pd.read_csv(observation_file, parse_dates=True)
observation_data['time'] = pd.to_datetime(observation_data['time'])
observation_data = observation_data.set_index('time')
observation_data = observation_data[observational_variable_keys]

# Filter the observation data to the comparison period
if comparison_period_months is not None:
    observation_data = observation_data[(observation_data.index.month >= comparison_period_months[0])
                                        & (observation_data.index.month < comparison_period_months[1])]

if comparison_period_hours is not None:
    observation_data = observation_data[(observation_data.index.hour >= comparison_period_hours[0])
                                        & (observation_data.index.hour < comparison_period_hours[1])]

if('GPP' in observational_variable_keys):
    # Convert observation GPP to be in the same units as the GPP output by JULES
    # umol -> mol: * 1e-6
    # molC -> gC: * 12.01
    # g -> kg: / 1000
    observation_data['GPP'] = observation_data['GPP'] * 1e-6 * 12.01 / 1000

print(observation_data.head())

obs_variable_weights = [1/np.mean(observation_data['GPP']), 1/np.mean(observation_data['LE'])]

print("Starting optimisation...")
optimise_variable(jules_executable_address,
                  master_namelist_address,
                  variable_names,
                  variable_namelists,
                  variable_namelist_files,
                  observation_data,
                  observational_variable_keys,
                  jules_out_variable_keys,
                  run_id_prefix,
                  max_iter = max_iter,
                  variable_initial_values = variable_initial_values,
                  variable_bounds = variable_bounds,
                  obs_variable_weights = obs_variable_weights,
                  output_folder = output_folder,
                  keep_dump_files = keep_dump_files,
                  tmp_folder = tmp_folder,
                  overwrite_tmp_files = overwrite_tmp_files,
                  overwrite_output_files = overwrite_output_files,
                  append_to_run_info = append_to_run_info,
                  save_rmse = save_rmse,
                  save_run_time = save_run_time,
                  minimize_method = minimize_method,
                  verbose = verbose)