from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_max
from xarray import open_dataset, concat
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import inspect
import sys
import copy as cp

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Inputs --
keys_of_interest = ["GPP",
                    "Qle"]

keys_of_interest_beta = keys_of_interest + ["fsmc"]
keys_of_interest_wp = keys_of_interest + ["psi_leaf_pft",
                                          "psi_root_zone_pft",
                                          "PLC_pft"]

plt_output_file = "../plots/increasing_drought_intensity/PLC_Plot_timeseries_with_lead_in_year.png"

smoothing_window = 4 # days

lower_percentile = 0.16
upper_percentile = 0.84

# Stress indicators
stress_indicator = ["beta",
                    "wp",
                    "wp",
                    "wp",
                    "wp",
                    "wp"]

wp_range = [-2.5,0] # MPa

# Plot formatting options
figsize = (10, 8)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 20}
tick_text  = {'labelsize': 20}

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
  ["../../outputs/increasing_drought_intensity_outputs/with_preceding_year/Base_JULES/",
  "../../outputs/increasing_drought_intensity_outputs/with_preceding_year/stom_opt_profit_max/"],
                                                               SOX_files=
  ["../../outputs/increasing_drought_intensity_outputs/with_preceding_year/stom_opt_sox/"],
                                                               impairment_files=
  ["../../outputs/increasing_drought_intensity_outputs/with_preceding_year/impairment_kmax/",
  "../../outputs/increasing_drought_intensity_outputs/with_preceding_year/impairment_whole_trunk/"],
                                                               experimental_file=
  ["../../outputs/increasing_drought_intensity_outputs/with_preceding_year/experimental_run/"])

# -- Load data runs --
JULES_output_data = []
for current_folder in JULES_output_files:

    print(f"Loading data from folder: {current_folder}")

    current_files = [f for f in os.listdir(current_folder) if f.endswith(".nc")]

    current_runs = []

    for file in current_files:
        print(f"  Loading file: {file}")
        current_array = open_dataset(os.path.join(current_folder, file))
        current_array = current_array.squeeze(dim=["x", "y"], drop=True)
        current_runs.append(cp.deepcopy(current_array))

    JULES_output_data.append(cp.deepcopy(current_runs))

# Reduce to keys of interest
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):
        if stress_indicator[i] == "beta":
            JULES_output_data[i][j] = JULES_output_data[i][j][keys_of_interest_beta]
        elif stress_indicator[i] == "wp":
            JULES_output_data[i][j] = JULES_output_data[i][j][keys_of_interest_wp]
        else:
            print(f"Error: Unknown stress indicator {stress_indicator[i]}")
            sys.exit(1)

        # Reduce to pft 0
        JULES_output_data[i][j] = JULES_output_data[i][j].sel(pft=0)

# Convert to daily data
print("Converting to daily data and smoothing")
for i in range(len(JULES_output_data)):
    print(f"  Processing {labels[i]} runs")
    for j in range(len(JULES_output_data[i])):
        print(f"    Processing data set {j+1} of {len(JULES_output_data[i])}")

        # Convert PLC to daily max
        # Make a separate version of this to override the mean calculation.
        if stress_indicator[i] == "wp":
            tmp = JULES_output_data[i][j]["PLC_pft"].resample(time="1D").max()

        # Calculate daily averages
        JULES_output_data[i][j] = JULES_output_data[i][j].resample(time="1D").mean()

        # total CO2 uptake
        JULES_output_data[i][j]["GPP"] = JULES_output_data[i][j]["GPP"] * 24 * 60 * 60 * 1000 # from kgC m-2 s-1 to gC m-2 day-1

        # Set the PLC to the daily max
        if stress_indicator[i] == "wp":
            JULES_output_data[i][j]["PLC_pft"] = cp.copy(tmp)

        # Smooth data with a rolling mean
        JULES_output_data[i][j] = JULES_output_data[i][j].rolling(time=smoothing_window, center=True, min_periods=1).mean()

# Combine runs
print("Combining runs")
combined_run_data_lower_percentile = []
combined_run_data_50th_percentile = []
combined_run_data_upper_percentile = []

for i in range(len(JULES_output_data)):
    print(f"  Processing {labels[i]} runs")
    combined_run = JULES_output_data[i][0]
    combined_run = combined_run.assign_coords({'run_id': 0})

    print(combined_run)

    for j in range(1, len(JULES_output_data[i])):
        print(f"    Processing data set {j+1} of {len(JULES_output_data[i])}")
        current_run = JULES_output_data[i][j]
        current_run = current_run.assign_coords({'run_id': j})
        combined_run = concat([combined_run, cp.deepcopy(current_run)], dim="run_id")

    combined_run_data_lower_percentile.append(combined_run.quantile(lower_percentile, dim="run_id"))
    combined_run_data_50th_percentile.append(combined_run.quantile(0.5, dim="run_id"))
    combined_run_data_upper_percentile.append(combined_run.quantile(upper_percentile, dim="run_id"))

# -- Plot data --
print("Plotting data...")

fig, axs = plt.subplots(4, 1, figsize=figsize, sharex=True)

# Plot runs
for i in range(len(combined_run_data_50th_percentile)):
    # GPP
    axs[0].plot(combined_run_data_50th_percentile[i]["time"],
                combined_run_data_50th_percentile[i]["GPP"],
                color=data_colours[i],
                label=labels[i])
    axs[0].fill_between(combined_run_data_50th_percentile[i]["time"].values,
                        combined_run_data_lower_percentile[i]["GPP"].values,
                        combined_run_data_upper_percentile[i]["GPP"].values,
                        color=data_colours[i],
                        alpha=0.3)

    # Qle
    axs[1].plot(combined_run_data_50th_percentile[i]["time"],
                combined_run_data_50th_percentile[i]["Qle"],
                color=data_colours[i],
                label=labels[i])
    axs[1].fill_between(combined_run_data_50th_percentile[i]["time"].values,
                        combined_run_data_lower_percentile[i]["Qle"].values,
                        combined_run_data_upper_percentile[i]["Qle"].values,
                        color=data_colours[i],
                        alpha=0.3)

    if stress_indicator[i] == "wp":

        # Psi_root
        axs[2].plot(combined_run_data_50th_percentile[i]["time"],
                    combined_run_data_50th_percentile[i]["psi_root_zone_pft"],
                    color=data_colours[i],
                    label=labels[i],
                    linestyle='--')

        # Psi_leaf
        axs[2].plot(combined_run_data_50th_percentile[i]["time"],
                    combined_run_data_50th_percentile[i]["psi_leaf_pft"],
                    color=data_colours[i],
                    label=labels[i])
        axs[2].fill_between(combined_run_data_50th_percentile[i]["time"].values,
                            combined_run_data_lower_percentile[i]["psi_leaf_pft"].values,
                            combined_run_data_upper_percentile[i]["psi_leaf_pft"].values,
                            color=data_colours[i],
                            alpha=0.3)

        # PLC
        axs[3].plot(combined_run_data_50th_percentile[i]["time"],
                    combined_run_data_50th_percentile[i]["PLC_pft"],
                    color=data_colours[i],
                    label=labels[i])
        axs[3].fill_between(combined_run_data_50th_percentile[i]["time"].values,
                            combined_run_data_lower_percentile[i]["PLC_pft"].values,
                            combined_run_data_upper_percentile[i]["PLC_pft"].values,
                            color=data_colours[i],
                            alpha=0.3)

    elif stress_indicator[i] == "beta":
        # fsmc
        axs[2].plot(combined_run_data_50th_percentile[i]["time"],
                    combined_run_data_50th_percentile[i]["fsmc"],
                    color=data_colours[i],
                    label=labels[i])
        axs[2].fill_between(combined_run_data_50th_percentile[i]["time"].values,
                            combined_run_data_lower_percentile[i]["fsmc"].values,
                            combined_run_data_upper_percentile[i]["fsmc"].values,
                            color=data_colours[i],
                            alpha=0.3)
# -- Format and save the plot --

# Set y-axis labels
axs[0].set_ylabel('GPP (gC $m^{-2}$ day$^{-1}$)')
axs[1].set_ylabel('Latent heat (W $m^{-2}$)')
axs[2].set_ylabel('Leaf water potential (MPa)')
axs[3].set_ylabel('maximum daily PLC (%)')

# Remove hspace
plt.subplots_adjust(hspace=0.0)

#plt.xlim(np.datetime64("2023-01-01"), np.datetime64("2026-01-01"))
axs[2].set_ylim(-2.5, 0)

# Add gridlines
for ax in axs:
    ax.grid(visible=True, which='major', color='lightgrey', linestyle='-')
    ax.grid(visible=True, which='minor', color='lightgrey', linestyle='-', alpha=0.2)
    ax.minorticks_on()

plt.savefig(plt_output_file, bbox_inches='tight', dpi=300)
plt.close()
