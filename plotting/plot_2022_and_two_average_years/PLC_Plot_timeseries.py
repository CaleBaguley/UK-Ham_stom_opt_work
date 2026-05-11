from email.policy import default

from scipy.stats import alpha
from xarray import open_dataset, concat
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import inspect
import pandas as pd
import matplotlib.dates as mdates

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Input variables --
# Stress indicators
stress_indicator = [#"beta",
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

# Plot settings
smoothing_window = 4

lower_percentile = 0.16
upper_percentile = 0.84

# Plot formatting options
figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 18}
tick_text  = {'labelsize': 20}

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
                                   [#"../../outputs/2022_and_two_average_years/Base_JULES/latest_run/",
                                    "../../outputs/2022_and_two_average_years/stom_opt_profit_max/latest_run/"
                                   ],
                                                               default_labels= ["Sperry"],#["Ctl", "Sperry"],
                                                               default_colours = ["red"],
                                                               SOX_files=
                                   ["../../outputs/2022_and_two_average_years/stom_opt_sox/latest_run/"
                                   ],
                                                               SOX_labels= ["SOX"],
                                                               impairment_files=
                                   ["../../outputs/2022_and_two_average_years/impairment_kmax/latest_run/",
                                    "../../outputs/2022_and_two_average_years/impairment_whole_trunk/latest_run/"
                                   ],
                                                               impairment_labels= ["Kmax\nimpairment", "Whole trunk\nimpairment"],
                                                               impairment_colours = ["purple","orange"],
                                                               experimental_file=
                                   ["../../outputs/2022_and_two_average_years/experimental_run/latest_run/"
                                   ],
                                                               experimental_label= ["Experimental"])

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
        data_list.append(deepcopy(current))
        current.close()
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

observation_data      = observation_data.rename(columns={"time": "DateTime"})
observation_data_2022 = observation_data_2022.rename(columns={"time": "DateTime"})

# Reduce to key observation data
observation_data      = observation_data[["DateTime", "LE", "GPP"]]
observation_data_2022 = observation_data_2022[["DateTime", "LE"]]

# Convert the date to a datetime object
observation_data['time']      = pd.to_datetime(observation_data['DateTime'])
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
# Run data
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):

        # Convert PLC to daily max
        # Make a separate version of this to override the mean calculation.
        if(stress_indicator[i] == 'wp'):
            #print(f"i = {i}, j = {j}, stress = {stress_indicator[i]}, file = {JULES_output_files[i] + JULES_output_file[i][j]}")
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

        # Convert PLC to daily max
        if(stress_indicator[i] == 'wp'):
            # Add the PLC to the dataset
            JULES_output_data[i][j][PLC_key] = tmp_plc_daily_max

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
    current_data_set = current_data_set.assign_coords({'run_year':JULES_output_year[i][0]})

    for j in range(1, len(JULES_output_data[i])):
        tmp_data_set = JULES_output_data[i][j].assign_coords({'run_year':JULES_output_year[i][j]})

        current_data_set = concat([current_data_set, tmp_data_set], dim='run_year')

    JULES_output_data_combined.append(deepcopy(current_data_set))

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

# Get the lower, 50th and upper percentiles for each day of the year i the observational data
observation_data_daily_lower_percentile = observation_data.groupby('day_of_year').quantile(lower_percentile, dim='time')
observation_data_daily_50               = observation_data.groupby('day_of_year').quantile(0.5, dim='time')
observation_data_daily_upper_percentile = observation_data.groupby('day_of_year').quantile(upper_percentile, dim='time')

# -- Plot the data --
fig, axs = plt.subplots(3, figsize=figsize, sharex=True)


for i in range(len(JULES_output_data_combined)):

    # Plot the GPP
    axs[0].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[gpp_key].values,
             label=labels[i], color=data_colours[i])

    axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[gpp_key].values,
                        alpha=0.3, color=data_colours[i])

    """axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.05, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(0.95, dim='run_year')[gpp_key].values,
                        alpha=0.3, color=data_colours[i])"""

    # Plot the latent heat
    axs[1].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[latent_heat_key].values,
             label=labels[i], color=data_colours[i])
    axs[1].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[latent_heat_key].values,
                        alpha=0.3, color=data_colours[i])
    """axs[1].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.05, dim='run_year')[latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(0.95, dim='run_year')[latent_heat_key].values,
                        alpha=0.3, color=data_colours[i])"""

    # Plot PLC
    if stress_indicator[i] == 'wp':
        axs[2].plot(JULES_output_data_combined[i].time.values,
                 JULES_output_data_combined[i].quantile(0.5, dim='run_year')[PLC_key].values,
                 label=labels[i], color=data_colours[i])
        axs[2].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[PLC_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[PLC_key].values,
                            alpha=0.3, color=data_colours[i])
        """axs[2].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='run_year')[PLC_key].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='run_year')[PLC_key].values,
                            alpha=0.3, color=data_colours[i])"""


# Plot observation data
axs[0].plot(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
            observation_data_daily_50[gpp_key].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)
axs[0].plot(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
            observation_data_daily_50[gpp_key].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)
axs[0].fill_between(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
                    observation_data_daily_lower_percentile[gpp_key].values[:-1],
                    observation_data_daily_upper_percentile[gpp_key].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")
axs[0].fill_between(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
                    observation_data_daily_lower_percentile[gpp_key].values[:-1],
                    observation_data_daily_upper_percentile[gpp_key].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")
"""axs[0].plot(observation_data_2022.time.values,
            observation_data_2022[gpp_key].values,
            color="black", label="Observation 2022", linestyle='-', linewidth=2)"""

axs[1].plot(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
            observation_data_daily_50['LE'].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)
axs[1].plot(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
            observation_data_daily_50['LE'].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)
axs[1].fill_between(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
                    observation_data_daily_lower_percentile['LE'].values[:-1],
                    observation_data_daily_upper_percentile['LE'].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")
axs[1].fill_between(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
                    observation_data_daily_lower_percentile['LE'].values[:-1],
                    observation_data_daily_upper_percentile['LE'].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")
axs[1].fill_between(observation_data_2022.time.values,
                    observation_data_2022['LE'].values,
                    observation_data_2022['LE'].values,
                    color="black", label="Observation 2022")


# Format the plot
# Set x range
axs[0].set_xlim([np.datetime64("2021-01-01"), np.datetime64("2024-01-01")])

# Remove hspace
plt.subplots_adjust(hspace=0.0)

# Set labels
axs[2].set_xlabel("Time")
# Set y-axis labels
axs[0].set_ylabel('GPP\n(gC $m^{-2}$ day$^{-1}$)', **axis_txt)
axs[1].set_ylabel('Latent heat\n(W $m^{-2}$)', **axis_txt)
axs[2].set_ylabel('maximum daily\nPLC (%)', **axis_txt)
# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(len(JULES_output_data_combined)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

# Add the observation lines to the legend
legend_labels.append(f"Obs")
legend_lines.append(plt.Line2D([0], [0], color="black", lw=2))

legend = axs[0].legend(legend_lines, legend_labels, ncol=1, loc="upper left", frameon = False,
                       **legend_txt, bbox_to_anchor=(0.83, 0.999))

# Set the x ticks to only show month
axs[2].xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs[2].xaxis.get_major_locator()))
current_x_ticks_labels = axs[2].get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs[2].set_xticklabels(current_x_ticks_labels, **axis_txt)

# set the x-axis label
axs[2].set_xlabel('')
text_instances = []
text_instances.append(plt.text(0.17, -0.21, 'Average year',
                               ha='center', va='top', transform=axs[2].transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.50, -0.21, '2022',
                               ha='center', va='top', transform=axs[2].transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.83, -0.21, 'Average year',
                               ha='center', va='top', transform=axs[2].transAxes, **axis_txt)
                      )

# Set the tick parameters
axs[0].tick_params(**tick_text)
axs[1].tick_params(**tick_text)
axs[2].tick_params(**tick_text)

# Adjust the margins
plt.subplots_adjust(left = 0.10, right=0.80, top=0.90, bottom=0.15)

# -- Save the plot --
plt.savefig("../plots/2022_and_two_normal_years/PLC_UK-Ham_2022_and_two_average_years_runs.png")

# -- Drop the last year --
axs[2].set_xlim([np.datetime64("2021-01-01"), np.datetime64("2023-01-01")])

# Remove the legend
#legend.remove()

# Update the right hand margin now the legend is removed
plt.subplots_adjust(right=0.95)

# Remove and re-add the text at the bottom of the plot
for txt in text_instances:
    txt.remove()
plt.text(0.25, -0.21, 'Average year', ha='center', va='top', transform=axs[2].transAxes, **axis_txt)
plt.text(0.75, -0.21, '2022', ha='center', va='top', transform=axs[2].transAxes, **axis_txt)

# Change x-axis ticks
# Set the x ticks to only show month
axs[2].xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs[2].xaxis.get_major_locator()))
current_x_ticks_labels = axs[2].get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs[2].set_xticklabels(current_x_ticks_labels, **axis_txt)

plt.savefig("../plots/2022_and_two_normal_years/PLC_UK-Ham_2022_and_one_average_year_runs.png")
plt.close()

# -- Print PLC at the end of each year --
for model in range(len(JULES_output_data_combined)):
    if stress_indicator[model] == 'wp':
        print(f"Model: {labels[model]}")
        for year in range(2021, 2024):
            end_of_year_date = np.datetime64(f"{year}-12-31")
            plc_value = JULES_output_data_combined[model].sel(time=end_of_year_date)[PLC_key].mean().values
            print(f"  PLC at end of {year}: {plc_value:.2f}%")
            print(f"  Max PLC in {year}: {JULES_output_data_combined[model].sel(time=slice(f'{year}-01-01', f'{year}-12-31'))[PLC_key].max().values:.2f}%")
