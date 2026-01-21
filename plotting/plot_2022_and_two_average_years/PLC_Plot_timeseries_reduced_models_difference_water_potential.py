from pickle import FALSE

from matplotlib.lines import lineStyles
from xarray import open_dataset, concat
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import inspect
import pandas as pd

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Input variables --

# Vulnerability curve:
P50 = -2.83  # MPa
P88 = -3.41  # MPa

c = np.log(np.log(1-0.5)/np.log(1-0.88)) / np.log(P50/P88)
b = P50 / (-np.log(0.5))**(1/c)

print("Vulnerability curve parameters:")
print(f" b: {b}, c: {c}")

def psi_from_plc(plc):
    """Calculate the water potential from the PLC using the vulnerability curve parameters."""
    psi = b * (np.log(100 / (100 - plc))) ** (1/c)
    return psi

PLC_values = np.linspace(0, 16, 17, endpoint=True)
PLC_water_potential = psi_from_plc(PLC_values)

print("PLC water potential values:")
for i in range(len(PLC_values)):
    print(f"PLC: {PLC_values[i]:.1f} %, psi: {PLC_water_potential[i]:.2f} MPa")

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

# Plot settings
smoothing_window = 4
fig_size = (10, 14)

lower_percentile = 0.16
upper_percentile = 0.84

# Drought period
start_of_drought_date = np.datetime64("2022-06-10")
end_of_drought_date = np.datetime64("2022-08-15")

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
                                                               [
                                                                   "../../outputs/2022_and_two_average_years/stom_opt_profit_max/latest_run/"],
                                                               default_labels=["profit\nmax"],
                                                               default_colours=["red"],
                                                               SOX_files=[],
                                                               impairment_files=
                                                               [
                                                                   "../../outputs/2022_and_two_average_years/impairment_kmax/latest_run/",
                                                                   "../../outputs/2022_and_two_average_years/impairment_whole_trunk/latest_run/"
                                                                   ],
                                                               impairment_labels=["kmax\nimpairment",
                                                                                  "whole\ntrunk\nimpairment"],
                                                               experimental_file=[],
                                                               experimental_label=[],
                                                               experimental_colour=[])

# Observation files
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"
observation_file_2022 = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_2022.csv"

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

# -- Load the observation data --
print("-- Load the observation data --")

observation_data = pd.read_csv(observation_file)
observation_data_2022 = pd.read_csv(observation_file_2022)

observation_data = observation_data.rename(columns={"time": "DateTime"})
observation_data_2022 = observation_data_2022.rename(columns={"time": "DateTime"})

# Reduce to key observation data
observation_data = observation_data[["DateTime", "LE", "GPP"]]
observation_data_2022 = observation_data_2022[["DateTime", "LE", "Rainf"]]

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['DateTime'])
observation_data_2022['time'] = pd.to_datetime(observation_data_2022['DateTime'])

# Convert to xarray
observation_data = observation_data.set_index('time')
observation_data = observation_data.to_xarray()

observation_data_2022 = observation_data_2022.set_index('time')
observation_data_2022 = observation_data_2022.to_xarray()

# -- Clean the data --
print("-- Clean the data --")
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):

        # Reduce to the variables of interest
        if stress_indicator[i] == 'beta':
            JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key, latent_heat_key, beta_key]]
        elif stress_indicator[i] == 'wp':
            JULES_output_data[i][j] = JULES_output_data[i][j][
                [gpp_key, latent_heat_key, psi_root_key, psi_leaf_key, PLC_key]]
        else:
            raise ValueError(f"The input stress for indicator run set {i} must be either 'beta' or 'wp'.")

        # Remove x and y coordinates
        JULES_output_data[i][j] = JULES_output_data[i][j].squeeze(['x', 'y'])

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
        tmp_leaf_water_potential_daily_min = JULES_output_data[i][j][psi_leaf_key].resample(time="1D").min()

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
        JULES_output_data[i][j][psi_leaf_key] = tmp_leaf_water_potential_daily_min

# observation data
# Convert to daily mean
observation_data = observation_data.resample(time="1D").mean()
observation_data_2022 = observation_data_2022.resample(time="1D").mean()

# -- Combine data --
print("-- Combine data --")
JULES_output_data_combined = []
for i in range(len(JULES_output_data)):
    # Setup variable to hold the combined data
    current_data_set = JULES_output_data[i][0]

    # Add and set value for the run year dimension
    current_data_set = current_data_set.assign_coords({'run_year': JULES_output_year[i][0]})

    for j in range(1, len(JULES_output_data[i])):
        tmp_data_set = JULES_output_data[i][j].assign_coords({'run_year': JULES_output_year[i][j]})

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
        JULES_output_data_combined[i][psi_root_key + '_dif'] = (JULES_output_data_combined[i][psi_root_key]
                                                                - JULES_output_data_combined[0][psi_root_key])

        JULES_output_data_combined[i][psi_leaf_key + '_dif'] = (JULES_output_data_combined[i][psi_leaf_key]
                                                                - JULES_output_data_combined[0][psi_leaf_key])

# -- Smooth the data --
print("-- Smooth the data --")
for i in range(len(JULES_output_data_combined)):
    for key in JULES_output_data_combined[i].keys():
        JULES_output_data_combined[i][key] = (JULES_output_data_combined[i][key].rolling(time=smoothing_window,
                                                                                         center=True,
                                                                                         min_periods=1).mean())
observation_data = (observation_data.rolling(time=smoothing_window,
                                             center=True,
                                             min_periods=1).mean())

observation_data_2022 = (observation_data_2022.rolling(time=smoothing_window,
                                                       center=True,
                                                       min_periods=1).mean())

# -- Combine observation data --
print("-- Combine observation data --")

# Calculate the day of year for the observation data
observation_data['day_of_year'] = observation_data['time'].dt.dayofyear

# Get the 25th, 50th and 75th percentiles for each day of the year i the observational data
observation_data_daily_lower_percentile = observation_data.groupby('day_of_year').quantile(lower_percentile, dim='time')
observation_data_daily_50 = observation_data.groupby('day_of_year').quantile(0.5, dim='time')
observation_data_daily_upper_percentile = observation_data.groupby('day_of_year').quantile(upper_percentile, dim='time')

# -- Print the maximum and minimum difference values --
print("-- Print the maximum and minimum difference values --")
print("GPP difference: ")
for i in range(1, len(JULES_output_data_combined)):

    label_a = labels[i].replace('\n', ' ')
    label_b = labels[0].replace('\n', ' ')
    print(f"Difference between {label_a} and {label_b} range:")

    median_gpp_dif = JULES_output_data_combined[i]['GPP_dif'].quantile(0.5, dim='run_year')
    std_gpp_dif = JULES_output_data_combined[i]['GPP_dif'].std(dim='run_year')

    median_gpp_dif_split = []
    std_gpp_dif_split = []
    min_gpp_dif_split = []
    max_gpp_dif_split = []
    min_gpp_dif_std_split = []
    max_gpp_dif_std_split = []
    min_gpp_dif_date_split = []
    max_gpp_dif_date_split = []

    for year in range(2021, 2024):
        median_gpp_dif_split.append(median_gpp_dif.sel(time=slice(f"{year}-01-01", f"{year}-12-31")))
        std_gpp_dif_split.append(std_gpp_dif.sel(time=slice(f"{year}-01-01", f"{year}-12-31")))

        min_index = median_gpp_dif_split[-1].values.argmin()
        max_index = median_gpp_dif_split[-1].values.argmax()

        min_gpp_dif_split.append(median_gpp_dif_split[-1].values[min_index])
        max_gpp_dif_split.append(median_gpp_dif_split[-1].values[max_index])

        min_gpp_dif_std_split.append(std_gpp_dif_split[-1].values[min_index])
        max_gpp_dif_std_split.append(std_gpp_dif_split[-1].values[max_index])

        min_gpp_dif_date_split.append(median_gpp_dif_split[-1].time.values[min_index])
        max_gpp_dif_date_split.append(median_gpp_dif_split[-1].time.values[max_index])

        print(f" {year}: min: {min_gpp_dif_split[-1]} +- {min_gpp_dif_std_split[-1]}, {min_gpp_dif_date_split[-1]}\n" +
              f"       max: {max_gpp_dif_split[-1]} +- {max_gpp_dif_std_split[-1]}, {max_gpp_dif_date_split[-1]}")

print("\nQle difference: ")
for i in range(1, len(JULES_output_data_combined)):

    label_a = labels[i].replace('\n', ' ')
    label_b = labels[0].replace('\n', ' ')
    print(f"Difference between {label_a} and {label_b} range:")

    median_Qle_dif = JULES_output_data_combined[i]['Qle_dif'].quantile(0.5, dim='run_year')
    std_Qle_dif = JULES_output_data_combined[i]['Qle_dif'].std(dim='run_year')

    median_Qle_dif_split = []
    std_Qle_dif_split = []
    min_Qle_dif_split = []
    max_Qle_dif_split = []
    min_Qle_dif_std_split = []
    max_Qle_dif_std_split = []
    min_Qle_dif_date_split = []
    max_Qle_dif_date_split = []

    for year in range(2021, 2024):
        median_Qle_dif_split.append(median_Qle_dif.sel(time=slice(f"{year}-01-01", f"{year}-12-31")))
        std_Qle_dif_split.append(std_Qle_dif.sel(time=slice(f"{year}-01-01", f"{year}-12-31")))

        min_index = median_Qle_dif_split[-1].values.argmin()
        max_index = median_Qle_dif_split[-1].values.argmax()

        min_Qle_dif_split.append(median_Qle_dif_split[-1].values[min_index])
        max_Qle_dif_split.append(median_Qle_dif_split[-1].values[max_index])

        min_Qle_dif_std_split.append(std_Qle_dif_split[-1].values[min_index])
        max_Qle_dif_std_split.append(std_Qle_dif_split[-1].values[max_index])

        min_Qle_dif_date_split.append(median_Qle_dif_split[-1].time.values[min_index])
        max_Qle_dif_date_split.append(median_Qle_dif_split[-1].time.values[max_index])

        print(f" {year}: min: {min_Qle_dif_split[-1]} +- {min_Qle_dif_std_split[-1]}, {min_Qle_dif_date_split[-1]}\n" +
              f"       max: {max_Qle_dif_split[-1]} +- {max_Qle_dif_std_split[-1]}, {max_Qle_dif_date_split[-1]}")

print("\nLeaf water potential difference: ")
for i in range(1, len(JULES_output_data_combined)):

    label_a = labels[i].replace('\n', ' ')
    label_b = labels[0].replace('\n', ' ')
    print(f"Difference between {label_a} and {label_b} range:")

    median_psi_dif = JULES_output_data_combined[i][psi_leaf_key + '_dif'].quantile(0.5, dim='run_year')
    std_psi_dif = JULES_output_data_combined[i][psi_leaf_key + '_dif'].std(dim='run_year')

    median_psi_dif_split = []
    std_psi_dif_split = []
    min_psi_dif_split = []
    max_psi_dif_split = []
    min_psi_dif_std_split = []
    max_psi_dif_std_split = []
    min_psi_dif_date_split = []
    max_psi_dif_date_split = []

    for year in range(2021, 2024):
        median_psi_dif_split.append(median_psi_dif.sel(time=slice(f"{year}-01-01", f"{year}-12-31")))
        std_psi_dif_split.append(std_psi_dif.sel(time=slice(f"{year}-01-01", f"{year}-12-31")))

        min_index = median_psi_dif_split[-1].values.argmin()
        max_index = median_psi_dif_split[-1].values.argmax()

        min_psi_dif_split.append(median_psi_dif_split[-1].values[min_index])
        max_psi_dif_split.append(median_psi_dif_split[-1].values[max_index])

        min_psi_dif_std_split.append(std_psi_dif_split[-1].values[min_index])
        max_psi_dif_std_split.append(std_psi_dif_split[-1].values[max_index])

        min_psi_dif_date_split.append(median_psi_dif_split[-1].time.values[min_index])
        max_psi_dif_date_split.append(median_psi_dif_split[-1].time.values[max_index])

        print(f" {year}: min: {min_psi_dif_split[-1]} +- {min_psi_dif_std_split[-1]}, {min_psi_dif_date_split[-1]}\n" +
              f"       max: {max_psi_dif_split[-1]} +- {max_psi_dif_std_split[-1]}, {max_psi_dif_date_split[-1]}")

# -- Plot the data --
fig, axs = plt.subplots(8, figsize=fig_size, sharex=True, height_ratios=[2, 1, 2, 1, 2, 1, 1, 2])

for i in range(len(JULES_output_data_combined)):

    # Plot the GPP
    axs[0].plot(JULES_output_data_combined[i].time.values,
                JULES_output_data_combined[i].quantile(0.5, dim='run_year')[gpp_key].values,
                label=labels[i],
                color=data_colours[i],
                zorder=3)

    axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[gpp_key].values,
                        alpha=0.5,
                        color=data_colours[i],
                        zorder=2)

    """axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.05, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(0.95, dim='run_year')[gpp_key].values,
                        alpha=0.3,
                        color=data_colours[i],
                        zorder = 1)"""

    # Plot the difference in GPP
    if i > 0:
        axs[1].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')['GPP_dif'].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder=3)
        axs[1].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')['GPP_dif'].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')['GPP_dif'].values,
                            alpha=0.5,
                            color=data_colours[i],
                            zorder=2)
        """axs[1].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')['GPP_dif'].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')['GPP_dif'].values,
                            alpha=0.3,
                            color=data_colours[i],
                            zorder = 1)"""

    # Plot the latent heat
    axs[2].plot(JULES_output_data_combined[i].time.values,
                JULES_output_data_combined[i].quantile(0.5, dim='run_year')[latent_heat_key].values,
                label=labels[i],
                color=data_colours[i],
                zorder=3)
    axs[2].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[
                            latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[
                            latent_heat_key].values,
                        alpha=0.5,
                        color=data_colours[i],
                        zorder=2)
    """axs[2].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.05, dim='run_year')[latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(0.95, dim='run_year')[latent_heat_key].values,
                        alpha=0.3,
                        color=data_colours[i],
                        zorder = 1)"""

    # Plot the difference in latent heat
    if i > 0:
        axs[3].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')['Qle_dif'].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder=3)
        axs[3].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')['Qle_dif'].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')['Qle_dif'].values,
                            alpha=0.5,
                            color=data_colours[i],
                            zorder=2)
        """axs[3].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')['Qle_dif'].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')['Qle_dif'].values,
                            alpha=0.3,
                            color=data_colours[i],
                            zorder = 1)"""

    if (stress_indicator[i] == 'wp'):

        # Plot leaf water potential
        axs[4].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_leaf_key].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder=3)
        axs[4].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[
                                psi_leaf_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[
                                psi_leaf_key].values,
                            alpha=0.5, color=data_colours[i],
                            zorder=2)
        """axs[4].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')[psi_leaf_key].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')[psi_leaf_key].values,
                            alpha=0.3, color=data_colours[i],
                            zorder = 1)"""

        # Plot the root water potential
        axs[4].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_root_key].values,
                    linestyle=':',
                    label=labels[i],
                    color=data_colours[i],
                    zorder=3)

        # Plot the difference in leaf water potential
        if (i > 0):
            axs[5].plot(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_root_key + '_dif'].values,
                        label=labels[i],
                        color=data_colours[i],
                        zorder=3)
            axs[5].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[
                                    psi_root_key + '_dif'].values,
                                JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[
                                    psi_root_key + '_dif'].values,
                                alpha=0.5, color=data_colours[i],
                                zorder=2)

            axs[6].plot(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_leaf_key + '_dif'].values,
                        label=labels[i],
                        color=data_colours[i],
                        zorder=3)
            axs[6].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[
                                    psi_leaf_key + '_dif'].values,
                                JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[
                                    psi_leaf_key + '_dif'].values,
                                alpha=0.5, color=data_colours[i],
                                zorder=2)

        # Plot PLC
        axs[7].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')[PLC_key].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder=3)
        axs[7].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[PLC_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[PLC_key].values,
                            alpha=0.5, color=data_colours[i],
                            zorder=2)
        """axs[6].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')[PLC_key].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')[PLC_key].values,
                            alpha=0.3, color=data_colours[i],
                            zorder = 1)"""

# Plot observation data
axs[0].fill_between(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
                    observation_data_daily_lower_percentile[gpp_key].values[:-1],
                    observation_data_daily_upper_percentile[gpp_key].values[:-1],
                    alpha=0.3, color="black",
                    label=f"Observation {int(lower_percentile * 100)}th-{int(upper_percentile * 100)}th percentile")
axs[0].fill_between(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
                    observation_data_daily_lower_percentile[gpp_key].values[:-1],
                    observation_data_daily_upper_percentile[gpp_key].values[:-1],
                    alpha=0.3, color="black",
                    label=f"Observation {int(lower_percentile * 100)}th-{int(upper_percentile * 100)}th percentile")
"""axs[0].plot(observation_data_2022.time.values,
            observation_data_2022[gpp_key].values,
            color="black", label="Observation 2022", linestyle='--', linewidth=2)"""

axs[2].fill_between(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
                    observation_data_daily_lower_percentile['LE'].values[:-1],
                    observation_data_daily_upper_percentile['LE'].values[:-1],
                    alpha=0.3, color="black",
                    label=f"Observation {int(lower_percentile * 100)}th-{int(upper_percentile * 100)}th percentile")
axs[2].fill_between(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
                    observation_data_daily_lower_percentile['LE'].values[:-1],
                    observation_data_daily_upper_percentile['LE'].values[:-1],
                    alpha=0.3, color="black",
                    label=f"Observation {int(lower_percentile * 100)}th-{int(upper_percentile * 100)}th percentile")
axs[2].fill_between(observation_data_2022.time.values,
                    observation_data_2022['LE'].values,
                    observation_data_2022['LE'].values,
                    color="black", label="Observation 2022")

"""# Add horizontal zero line to the difference plots
axs[1].axhline(0, color='black', lw=0.5, ls='--')
axs[3].axhline(0, color='black', lw=0.5, ls='--')
axs[5].axhline(0, color='black', lw=0.5, ls='--')"""

# Add PLC lines to the water potential plot
for val in PLC_water_potential:
    axs[4].axhline(val, color='black', lw=0.5, ls='--', alpha=0.5)

# Mark the 2022 drought period
for ax in axs:
    ax.axvspan(start_of_drought_date, end_of_drought_date, alpha=0.5, color='grey', zorder=0)

# Format the plot
# Set x range
axs[0].set_xlim([np.datetime64("2021-01-01"), np.datetime64("2024-01-01")])

# Remove hspace
plt.subplots_adjust(hspace=0.0)

# Set labels
axs[6].set_xlabel("Time")
axs[0].set_ylabel('GPP\n(gC $m^{-2}$ day$^{-1}$)')
axs[1].set_ylabel('GPP difference\n(gC $m^{-2}$ day$^{-1}$)')
axs[2].set_ylabel('Latent heat\n(W $m^{-2}$)')
axs[3].set_ylabel('Latent heat\ndifference\n(W $m^{-2}$)')
axs[4].set_ylabel('leaf water\npotential\n(MPa)')
axs[5].set_ylabel("root water\npotential\ndifference\n($MPa$)")
axs[6].set_ylabel("leaf water\npotential\ndifference\n($MPa$)")
axs[7].set_ylabel('maximum daily\nPLC (%)')

for current_axs in axs:
    current_axs.grid(visible=True, which='major', axis='both', color='black', linestyle='-', linewidth=0.25, alpha=0.5)
    current_axs.grid(visible=True, which='minor', axis='both', color='black', linestyle='-', linewidth=0.1, alpha=0.2)
    current_axs.minorticks_on()

# Cap the y-axis of the difference plots
cap_ylim_mask = [False,
                 False,
                 False,
                 False,
                 False,
                 False,
                 False,
                 False]
cap_ylim_values = [6,
                   6,
                   6,
                   6,
                   6,
                   31,
                   6,
                   6]
for i in np.argwhere(cap_ylim_mask).flatten():
    yrange = axs[i].get_ylim()
    yrange_min = max(yrange[0], -cap_ylim_values[i])
    yrange_max = min(yrange[1], cap_ylim_values[i])
    axs[i].set_ylim(yrange_min, yrange_max)

# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(len(JULES_output_data_combined)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

# Add the observation lines to the legend
legend_labels.append(f"Observation\n{int(lower_percentile * 100)}th-{int(upper_percentile * 100)}th\npercentile")
legend_lines.append(plt.Line2D([0], [0], color="black", lw=2, alpha=0.3))

axs[0].legend(legend_lines, legend_labels, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0))

plt.subplots_adjust(left=0.1, right=0.85, top=0.95, bottom=0.05)

# -- Save the plot --
plt.savefig(
    "../plots/2022_and_two_normal_years/PLC_UK-Ham_2022_and_two_averge_years_reduced_models_with_difference.png",
    dpi=300)
plt.close()
