from xarray import open_dataset, concat
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Input variables --
# Stress indicators
stress_indicator = ["wp",
                    "wp",
                    "wp"]

# Keys
gpp_key = "GPP"
latent_heat_key = "Qle"
beta_key = "fsmc"
psi_root_key = "psi_root_zone_pft"
psi_leaf_key = "psi_leaf_pft"
PLC_key = "PLC_pft"

# Labels
labels = ["profit max", "kmax impairment", "whole trunk impairment"]

# Plot settings
smoothing_window = 30
fig_size = (10, 8)

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
                                   ["../../outputs/post_2022_average_year/stom_opt_profit_max/latest_run/"],
                                                               default_labels = ["profit_max"],
                                                               default_colours = ["red"],
                                                               impairment_files=
                                   ["../../outputs/post_2022_average_year/impairment_kmax/latest_run/",
                                    "../../outputs/post_2022_average_year/impairment_whole_trunk/latest_run/"
                                   ],
                                                               experimental_file=[],
                                                               experimental_label=[],
                                                               experimental_colour=[])

# -- Load the JULES output files --
print("-- Load the JULES output files --")
JULES_output_data = []
JULES_output_file = []
JULES_output_year = []

for run_folder in JULES_output_files:
    # Grab all the JULES output files in the folder
    files = [f for f in os.listdir(run_folder) if f.endswith('.nc')]

    # Load the JULES output files
    data_list = []
    file_list = []
    year = []

    for file in files:
        current = open_dataset(run_folder + file)
        data_list.append(deepcopy(open_dataset(run_folder + file)))
        file_list.append(file)
        year.append(int(file.split("_")[-1].split(".")[0]))

    # Add to the JULES output data list
    JULES_output_data.append(deepcopy(data_list))
    JULES_output_file.append(deepcopy(file_list))
    JULES_output_year.append(deepcopy(year))

# -- Clean the data --
print("-- Clean the data --")
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):

        # Reduce to the variables of interest
        if stress_indicator[i] == 'beta':
            JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key, latent_heat_key, beta_key]]
        elif stress_indicator[i] == 'wp':
            JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key, latent_heat_key, psi_root_key, psi_leaf_key, PLC_key]]
        else:
            raise ValueError(f"The input stress for indicator run set {i} must be either 'beta' or 'wp'.")

        # Remove x and y coordinates
        JULES_output_data[i][j] = JULES_output_data[i][j].squeeze(['x','y'])

        # Remove latitude and longitude coordinates
        JULES_output_data[i][j] = JULES_output_data[i][j].drop_vars(["latitude", "longitude"])

        # Select pft 0
        JULES_output_data[i][j] = JULES_output_data[i][j].isel(pft=0)

# -- Convert to daily values --
print("-- Convert to daily values --")
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):


        # Convert PLC to daily max
        # Make a separate version of this to override the mean calculation.
        tmp_plc_daily_max = JULES_output_data[i][j][PLC_key].resample(time="1D").max()

        # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
        # kgC -> gC: * 1000
        # s-1 -> timestep-1: * timestep
        timestep = JULES_output_data[i][j]["time"].values[1] - JULES_output_data[i][j]["time"].values[0]
        timestep = timestep.astype("timedelta64[s]").astype(int)
        JULES_output_data[i][j][gpp_key] = JULES_output_data[i][j][gpp_key] * 1000 * timestep

        # Convert to daily mean
        JULES_output_data[i][j] = JULES_output_data[i][j].resample(time="1D").mean()

        # Convert GPP to daily total
        steps_per_day = np.timedelta64(1, 'D').astype('timedelta64[s]').astype(int) / timestep
        JULES_output_data[i][j][gpp_key] = JULES_output_data[i][j][gpp_key] * steps_per_day

        # Set PLC to the daily maximum
        JULES_output_data[i][j][PLC_key] = tmp_plc_daily_max

# -- Combine data --
print("-- Combine data --")
JULES_output_data_combined = []
for i in range(len(JULES_output_data)):
    # Setup variable to hold the combined data
    current_data_set = JULES_output_data[i][0]

    # Add and set value for the run year dimension
    current_data_set = current_data_set.assign_coords({'run_year':JULES_output_year[i][0]})

    for j in range(1, len(JULES_output_data[i])):
        tmp_data_set = JULES_output_data[i][j].assign_coords({'run_year':JULES_output_year[i][j]})

        current_data_set = concat([current_data_set, tmp_data_set], dim='run_year')

    JULES_output_data_combined.append(deepcopy(current_data_set))

# -- Create difference data --
print("-- Create difference data --")
JULES_output_data_difference = []
for i in range(1, len(JULES_output_data_combined)):
    # Calculate difference in GPP
    JULES_output_data_combined[i]['GPP_dif'] = (JULES_output_data_combined[i][gpp_key]
                                                - JULES_output_data_combined[0][gpp_key])

    # Calculate difference in latent heat
    JULES_output_data_combined[i]['Qle_dif'] = (JULES_output_data_combined[i][latent_heat_key]
                                                - JULES_output_data_combined[0][latent_heat_key])

    # Calculate difference in leaf water potential
    if stress_indicator[i] == 'wp':
        JULES_output_data_combined[i][psi_leaf_key + '_dif'] = (JULES_output_data_combined[i][psi_leaf_key]
                                                                - JULES_output_data_combined[0][psi_leaf_key])

# -- Smooth the data --
print("-- Smooth the data --")
for i in range(len(JULES_output_data_combined)):
    for key in JULES_output_data_combined[i].keys():
        JULES_output_data_combined[i][key] = (JULES_output_data_combined[i][key].rolling(time=smoothing_window,
                                                                                         center=True,
                                                                                         min_periods=1).mean())

# -- Print the maximum and minimum difference values --
print("-- Print the maximum and minimum difference values --")
print("2022-2023 GPP difference: ")
for i in range(1, len(JULES_output_data_combined)):

    median_gpp_dif = JULES_output_data_combined[i]['GPP_dif'].quantile(0.5, dim='run_year')

    median_gpp_dif_2022 = median_gpp_dif.sel(time=slice("2022-01-01","2022-12-31"))
    median_gpp_dif_2023 = median_gpp_dif.sel(time=slice("2023-01-01","2023-12-31"))

    print(f"Difference between {labels[i]} and {labels[0]} range:")
    print(f" 2022: [{median_gpp_dif_2022.values.min()}, {median_gpp_dif_2022.values.max()}]")
    print(f" 2023: [{median_gpp_dif_2023.values.min()}, {median_gpp_dif_2023.values.max()}]")

print("\n2022-2023 Qle difference: ")
for i in range(1, len(JULES_output_data_combined)):

    median_Qle_dif = JULES_output_data_combined[i]['Qle_dif'].quantile(0.5, dim='run_year')

    median_Qle_dif_2022 = median_Qle_dif.sel(time=slice("2022-01-01","2022-12-31"))
    median_Qle_dif_2023 = median_Qle_dif.sel(time=slice("2023-01-01","2023-12-31"))

    print(f"Difference between {labels[i]} and {labels[0]} range:")
    print(f" 2022: [{median_Qle_dif_2022.values.min()}, {median_Qle_dif_2022.values.max()}]")
    print(f" 2023: [{median_Qle_dif_2023.values.min()}, {median_Qle_dif_2023.values.max()}]")

# -- Plot the data --
fig, axs = plt.subplots(7, figsize=fig_size, sharex=True, height_ratios = [2,1,2,1,2,1,2])


for i in range(len(JULES_output_data_combined)):

    # Plot the GPP
    axs[0].plot(JULES_output_data_combined[i].time.values,
                JULES_output_data_combined[i].quantile(0.5, dim='run_year')[gpp_key].values,
                label=labels[i],
                color=data_colours[i],
                zorder = 3)

    axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.25, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(0.75, dim='run_year')[gpp_key].values,
                        alpha=0.5,
                        color=data_colours[i],
                        zorder = 2)

    axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.05, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(0.95, dim='run_year')[gpp_key].values,
                        alpha=0.3,
                        color=data_colours[i],
                        zorder = 1)

    # Plot the difference in GPP
    if i > 0:
        axs[1].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')['GPP_dif'].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder = 3)
        axs[1].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.25, dim='run_year')['GPP_dif'].values,
                            JULES_output_data_combined[i].quantile(0.75, dim='run_year')['GPP_dif'].values,
                            alpha=0.5,
                            color=data_colours[i],
                            zorder = 2)
        axs[1].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')['GPP_dif'].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')['GPP_dif'].values,
                            alpha=0.3,
                            color=data_colours[i],
                            zorder = 1)

    # Plot the latent heat
    axs[2].plot(JULES_output_data_combined[i].time.values,
                JULES_output_data_combined[i].quantile(0.5, dim='run_year')[latent_heat_key].values,
                label=labels[i],
                color=data_colours[i],
                zorder = 3)
    axs[2].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.25, dim='run_year')[latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(0.75, dim='run_year')[latent_heat_key].values,
                        alpha=0.5,
                        color=data_colours[i],
                        zorder = 2)
    axs[2].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.05, dim='run_year')[latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(0.95, dim='run_year')[latent_heat_key].values,
                        alpha=0.3,
                        color=data_colours[i],
                        zorder = 1)

    # Plot the difference in latent heat
    if i > 0:
        axs[3].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')['Qle_dif'].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder = 3)
        axs[3].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.25, dim='run_year')['Qle_dif'].values,
                            JULES_output_data_combined[i].quantile(0.75, dim='run_year')['Qle_dif'].values,
                            alpha=0.5,
                            color=data_colours[i],
                            zorder = 2)
        axs[3].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')['Qle_dif'].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')['Qle_dif'].values,
                            alpha=0.3,
                            color=data_colours[i],
                            zorder = 1)

    if stress_indicator[i] == 'wp':

        # Plot leaf water potential
        axs[4].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_leaf_key].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder = 3)
        axs[4].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.25, dim='run_year')[psi_leaf_key].values,
                            JULES_output_data_combined[i].quantile(0.75, dim='run_year')[psi_leaf_key].values,
                            alpha=0.5, color=data_colours[i],
                            zorder = 2)
        axs[4].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')[psi_leaf_key].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')[psi_leaf_key].values,
                            alpha=0.3, color=data_colours[i],
                            zorder = 1)

        # Plot the difference in leaf water potential
        if i > 0:
            axs[5].plot(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_leaf_key + '_dif'].values,
                        label=labels[i],
                        color=data_colours[i],
                        zorder=3)
            axs[5].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(0.25, dim='run_year')[psi_leaf_key+ '_dif'].values,
                                JULES_output_data_combined[i].quantile(0.75, dim='run_year')[psi_leaf_key+ '_dif'].values,
                                alpha=0.5, color=data_colours[i],
                                zorder=2)
            axs[5].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(0.05, dim='run_year')[psi_leaf_key+ '_dif'].values,
                                JULES_output_data_combined[i].quantile(0.95, dim='run_year')[psi_leaf_key+ '_dif'].values,
                                alpha=0.3, color=data_colours[i],
                                zorder=1)

        # Plot PLC
        axs[6].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')[PLC_key].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder = 3)
        axs[6].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.25, dim='run_year')[PLC_key].values,
                            JULES_output_data_combined[i].quantile(0.75, dim='run_year')[PLC_key].values,
                            alpha=0.5, color=data_colours[i],
                            zorder = 2)
        axs[6].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')[PLC_key].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')[PLC_key].values,
                            alpha=0.3, color=data_colours[i],
                            zorder = 1)

# Add horizontal zero line to the difference plots
axs[1].axhline(0, color='black', lw=0.5, ls='--')
axs[3].axhline(0, color='black', lw=0.5, ls='--')
axs[5].axhline(0, color='black', lw=0.5, ls='--')

# Format the plot
# Set x range
axs[0].set_xlim([np.datetime64("2022-01-01"), np.datetime64("2024-01-01")])

# Remove hspace
plt.subplots_adjust(hspace=0.0)

# Set labels
axs[6].set_xlabel("Time")
axs[0].set_ylabel('GPP\n(gC $m^{-2}$ day$^{-1}$)')
axs[1].set_ylabel('GPP difference\n(gC $m^{-2}$ day$^{-1}$)')
axs[2].set_ylabel('Latent heat\n(W $m^{-2}$)')
axs[3].set_ylabel('Latent heat\ndifference\n(W $m^{-2}$)')
axs[4].set_ylabel('leaf water\npotential\n(MPa)')
axs[5].set_ylabel("leaf water\npotential\ndifference\n(MPa)")
axs[6].set_ylabel('maximum daily\nPLC (%)')

# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(len(JULES_output_data_combined)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

axs[0].legend(legend_lines, legend_labels, ncol=3, loc="upper left")

# -- Save the plot --
plt.savefig("../plots/PLC_UK-Ham_post_2022_runs_reduced_models_with_difference.png")
plt.close()

