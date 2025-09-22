from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_max
from xarray import open_dataset
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import inspect
import sys

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# --options--
smoothing = 4
plc_key = "PLC_pft"


lower_percentile = 0.0015
upper_percentile = 0.9985

# Stress indicators
stress_indicator = ["beta",
                    "wp",
                    "wp",
                    "wp",
                    "wp",
                    "wp"]

# Keys
gpp_key = "GPP"
latent_heat_key = "Qle"
beta_key = "fsmc"
psi_root_key = "psi_root_zone_pft"
psi_leaf_key = "psi_leaf_pft"
PLC_key = "PLC_pft"

# Plot formatting options
figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 20}
tick_text  = {'labelsize': 20}

# -- Handle input arguments --
# handle 2022 run data
JULES_output_files_2022, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
  ["../../outputs/2022_output/Base_JULES/latest_run/UK-Ham_fluxnet2022_Base_JULES.UK-Ham.nc",
   "../../outputs/2022_output/stom_opt_profit_max/latest_run/UK-Ham_fluxnet2022_profit_max.UK-Ham.nc"
  ],
                                                               SOX_files=
  ["../../outputs/2022_output/stom_opt_sox/latest_run/UK-Ham_fluxnet2022_SOX.UK-Ham.nc"],
                                                               impairment_files=
  ["../../outputs/2022_output/impairment_kmax/latest_run/UK-Ham_fluxnet2022_impairment_kmax.UK-Ham.nc",
   "../../outputs/2022_output/impairment_whole_trunk/latest_run/UK-Ham_fluxnet2022_impairment_whole_trunk.UK-Ham.nc"],
                                                               experimental_file=
  ["../../outputs/2022_output/experimental_run/latest_run/UK-Ham_fluxnet2022_experimental_run.UK-Ham.nc"])

# handle other year run data
JULES_output_files_other_years, labels, data_colours = run_input_handeling(sys.argv,
                                                                           default_files =
  ["../../outputs/Base_JULES/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
   "../../outputs/stom_opt_profit_max/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"],
                                                               SOX_files=
  ["../../outputs/stom_opt_sox/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"],
                                                               impairment_files=
  ["../../outputs/impairment_kmax/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
   "../../outputs/impairment_whole_trunk/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"],
                                                               experimental_file=
  ["../../outputs/experimental_run/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"])

# -- Load the JULES output data --

JULES_output_data_2022 = []
JULES_output_data_other_years = []

# Load the JULES output files
for file in JULES_output_files_2022:
    current_array = open_dataset(file)
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)
    JULES_output_data_2022.append(current_array)

for file in JULES_output_files_other_years:
    current_array = open_dataset(file)
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)
    JULES_output_data_other_years.append(current_array)

# -- Clean the data --
print("-- Clean the data --")

# clean 2022 run data
for i in range(len(JULES_output_data_2022)):

    # Reduce to the variables of interest
    if stress_indicator[i] == 'beta':
        JULES_output_data_2022[i] = JULES_output_data_2022[i][[gpp_key, latent_heat_key, beta_key]]
    elif stress_indicator[i] == 'wp':
        JULES_output_data_2022[i] = JULES_output_data_2022[i][[gpp_key, latent_heat_key, psi_root_key, psi_leaf_key, PLC_key]]
    else:
        raise ValueError(f"The input stress for indicator run set {i} must be either 'beta' or 'wp'.")

    # Select pft 0
    JULES_output_data_2022[i] = JULES_output_data_2022[i].isel(pft=0)

# clean other year run data
for i in range(len(JULES_output_data_other_years)):

    # Reduce to the variables of interest
    if stress_indicator[i] == 'beta':
        JULES_output_data_other_years[i] = JULES_output_data_other_years[i][[gpp_key, latent_heat_key, beta_key]]
    elif stress_indicator[i] == 'wp':
        JULES_output_data_other_years[i] = JULES_output_data_other_years[i][[gpp_key, latent_heat_key, psi_root_key, psi_leaf_key, PLC_key]]
    else:
        raise ValueError(f"The input stress for indicator run set {i} must be either 'beta' or 'wp'.")

    # Select pft 0
    JULES_output_data_other_years[i] = JULES_output_data_other_years[i].isel(pft=0)

# -- Convert to daily values --
print("-- Convert to daily values --")
# 2022 Run data
for i in range(len(JULES_output_data_2022)):

    # Convert PLC to daily max
    # Make a separate version of this to override the mean calculation.
    if(stress_indicator[i] == 'wp'):
        tmp_plc_daily_max = JULES_output_data_2022[i][PLC_key].resample(time="1D").max()

    # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
    # kgC -> gC: * 1000
    # s-1 -> timestep-1: * timestep
    timestep = JULES_output_data_2022[i]["time"].values[1] - JULES_output_data_2022[i]["time"].values[0]
    timestep = timestep.astype("timedelta64[s]").astype(int)
    JULES_output_data_2022[i][gpp_key] = JULES_output_data_2022[i][gpp_key] * 1000 * timestep

    # Convert to daily mean
    JULES_output_data_2022[i] = JULES_output_data_2022[i].resample(time="1D").mean()

    # Convert GPP to daily total
    steps_per_day = np.timedelta64(1, 'D').astype('timedelta64[s]').astype(int) / timestep
    JULES_output_data_2022[i][gpp_key] = JULES_output_data_2022[i][gpp_key] * steps_per_day

    # Convert PLC to daily max
    if(stress_indicator[i] == 'wp'):
        # Add the PLC to the dataset
        JULES_output_data_2022[i][PLC_key] = tmp_plc_daily_max

# other years Run data
for i in range(len(JULES_output_data_other_years)):

    # Convert PLC to daily max
    # Make a separate version of this to override the mean calculation.
    if(stress_indicator[i] == 'wp'):
        tmp_plc_daily_max = JULES_output_data_other_years[i][PLC_key].resample(time="1D").max()

    # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
    # kgC -> gC: * 1000
    # s-1 -> timestep-1: * timestep
    timestep = JULES_output_data_other_years[i]["time"].values[1] - JULES_output_data_other_years[i]["time"].values[0]
    timestep = timestep.astype("timedelta64[s]").astype(int)
    JULES_output_data_other_years[i][gpp_key] = JULES_output_data_other_years[i][gpp_key] * 1000 * timestep

    # Convert to daily mean
    JULES_output_data_other_years[i] = JULES_output_data_other_years[i].resample(time="1D").mean()

    # Convert GPP to daily total
    steps_per_day = np.timedelta64(1, 'D').astype('timedelta64[s]').astype(int) / timestep
    JULES_output_data_other_years[i][gpp_key] = JULES_output_data_other_years[i][gpp_key] * steps_per_day

    # Convert PLC to daily max
    if(stress_indicator[i] == 'wp'):
        # Add the PLC to the dataset
        JULES_output_data_other_years[i][PLC_key] = tmp_plc_daily_max

# -- Smooth the data --
print("-- Smoothing data --")
# smooth the 2022 run data
for i in range(len(JULES_output_data_2022)):
    JULES_output_data_2022[i] = JULES_output_data_2022[i].rolling(time=smoothing, center=True, min_periods=1).mean()

# smooth the other year run data
for i in range(len(JULES_output_data_other_years)):
    JULES_output_data_other_years[i] = JULES_output_data_other_years[i].rolling(time=smoothing, center=True, min_periods=1).mean()

# -- Create average year data --
print("-- Creating average year data --")

JULES_output_data_average_year_lower_percentile = []
JULES_output_data_average_year_50th_percentile = []
JULES_output_data_average_year_upper_percentile = []

for i in range(len(JULES_output_data_other_years)):

    # Create a new xarray dataset to hold the average year data
    current_average_year_lower_precentile = (JULES_output_data_other_years[i].groupby('time.dayofyear')
                                             .quantile(lower_percentile, dim='time', skipna=True))
    current_average_year_50th_percentile  = (JULES_output_data_other_years[i].groupby('time.dayofyear')
                                             .quantile(0.5, dim='time', skipna=True))
    current_average_year_upper_precentile = (JULES_output_data_other_years[i].groupby('time.dayofyear')
                                             .quantile(upper_percentile, dim='time', skipna=True))

    # Append the average year data to the list
    JULES_output_data_average_year_lower_percentile.append(current_average_year_lower_precentile)
    JULES_output_data_average_year_50th_percentile.append(current_average_year_50th_percentile)
    JULES_output_data_average_year_upper_percentile.append(current_average_year_upper_precentile)

# -- Plot the data --
print("-- Plotting the data --")

for i in range(len(JULES_output_data_2022)):

    # Create figure and axis
    fig, axs = plt.subplots(3, figsize=figsize, sharex=True)

    # Plot the average year data
    axs[0].fill_between(JULES_output_data_2022[i]['time'].values,
                        JULES_output_data_average_year_lower_percentile[i][gpp_key].values,
                        JULES_output_data_average_year_upper_percentile[i][gpp_key].values,
                        color='lightgrey', label=f"{int(lower_percentile*100)}-{int(upper_percentile*100)}th Percentile Range")

    axs[0].plot(JULES_output_data_2022[i]['time'].values,
                JULES_output_data_average_year_50th_percentile[i][gpp_key].values,
                color='grey', label='Median Average Year', linewidth=2)

    # Plot the 2022 run data
    axs[0].plot(JULES_output_data_2022[i]['time'].values,
                JULES_output_data_2022[i][gpp_key].values,
                color=data_colours[i], label=labels[i], linewidth=2)

    # Plot latent heat
    axs[1].fill_between(JULES_output_data_2022[i]['time'].values,
                        JULES_output_data_average_year_lower_percentile[i][latent_heat_key].values,
                        JULES_output_data_average_year_upper_percentile[i][latent_heat_key].values,
                        color='lightgrey', label=f"{int(lower_percentile*100)}-{int(upper_percentile*100)}th Percentile Range")

    axs[1].plot(JULES_output_data_2022[i]['time'].values,
                JULES_output_data_average_year_50th_percentile[i][latent_heat_key].values,
                color='grey', label='Median Average Year', linewidth=2)

    axs[1].plot(JULES_output_data_2022[i]['time'].values,
                JULES_output_data_2022[i][latent_heat_key].values,
                color=data_colours[i], label=labels[i], linewidth=2)

    # Plot water stress indicator
    if stress_indicator[i] == 'beta':
        axs[2].fill_between(JULES_output_data_2022[i]['time'].values,
                            JULES_output_data_average_year_lower_percentile[i][beta_key].values,
                            JULES_output_data_average_year_upper_percentile[i][beta_key].values,
                            color='lightgrey', label=f"{int(lower_percentile*100)}-{int(upper_percentile*100)}th Percentile Range")

        axs[2].plot(JULES_output_data_2022[i]['time'].values,
                    JULES_output_data_average_year_50th_percentile[i][beta_key].values,
                    color='grey', label='Median Average Year', linewidth=2)

        axs[2].plot(JULES_output_data_2022[i]['time'].values,
                    JULES_output_data_2022[i][beta_key].values,
                    color=data_colours[i], label=labels[i], linewidth=2)

        axs[2].set_ylabel('Fractional soil\nmoisture content', wrap=True, **axis_txt)
        axs[2].set_ylim(-0.05, 1.05)

    elif stress_indicator[i] == 'wp':
        axs[2].fill_between(JULES_output_data_2022[i]['time'].values,
                            JULES_output_data_average_year_lower_percentile[i][psi_leaf_key].values,
                            JULES_output_data_average_year_upper_percentile[i][psi_leaf_key].values,
                            color='lightgrey', label=f"{int(lower_percentile*100)}-{int(upper_percentile*100)}th Percentile Range")

        axs[2].plot(JULES_output_data_2022[i]['time'].values,
                    JULES_output_data_average_year_50th_percentile[i][psi_leaf_key].values,
                    color='grey', label='Median Average Year', linewidth=2)

        axs[2].plot(JULES_output_data_2022[i]['time'].values,
                    JULES_output_data_2022[i][psi_leaf_key].values,
                    color=data_colours[i], label=labels[i], linewidth=2)

        axs[2].set_ylabel('Leaf water\npotential (MPa)', wrap=True, **axis_txt)
        #axs[2].set_ylim(-4, 0)

    # Format the plots
    axs[0].set_ylabel('GPP\n($gC\ m^{-2}\ day^{-1}$)', wrap=True, **axis_txt)
    axs[1].set_ylabel('Latent heat\n($W\ m^{-2}$)', wrap=True, **axis_txt)

    plt.subplots_adjust(hspace=0.)

    axs[0].set_title(labels[i], **title_txt)
    axs[0].legend(loc='upper left', **legend_txt)

    plt.savefig(f"../plots/2022_and_two_normal_years/2022_vs_average_year_comparison_{labels[i].replace(' ', '_')}.png",
                dpi=300, bbox_inches='tight')

    plt.close()
