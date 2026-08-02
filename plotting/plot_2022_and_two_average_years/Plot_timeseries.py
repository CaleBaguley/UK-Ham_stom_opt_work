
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
calculate_percentage_differences = False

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

line_width = 3

bootstrap_samples = 1000

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
                                   ["../../outputs/2022_and_two_average_years/Base_JULES/latest_run/",
                                    "../../outputs/2022_and_two_average_years/stom_opt_profit_max/latest_run/"
                                   ],
                                                               default_labels= ["JULES", "Sperry"],
                                                               SOX_files=
                                   ["../../outputs/2022_and_two_average_years/stom_opt_sox/latest_run/"
                                   ],
                                                               SOX_labels= ["SOX"],
                                                               impairment_files=
                                   ["../../outputs/2022_and_two_average_years/impairment_kmax/latest_run/",
                                    "../../outputs/2022_and_two_average_years/impairment_whole_trunk/latest_run/"
                                   ],
                                                               impairment_labels= ["Kmax\nimpairment", "Whole trunk\nimpairment"],
                                                               experimental_file=
                                   ["../../outputs/2022_and_two_average_years/experimental_run/latest_run/"
                                   ],
                                                               experimental_label= ["Experimental"])

labels_single_line = [label.replace('\n', ' ') for label in labels]

# Observation files
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"
observation_file_2022 = "~/Desktop/JULES/data/Alice_Holt/data/2022_Observed_LE_GPP.csv"

# Flag if beta indicator is used
uses_beta_indicator = any([indicator == 'beta' for indicator in stress_indicator])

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
        year.append(int(file.split("_")[-1].split(".")[0]) + 10000*int(file.split("_")[-3]))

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
observation_data_2022 = observation_data_2022[["DateTime", "LE", "GPP"]]

# Convert the date to a datetime object
observation_data['time']      = pd.to_datetime(observation_data['DateTime'])
observation_data_2022['time'] = pd.to_datetime(observation_data_2022['DateTime'])

print(observation_data_2022['time'])
print(pd.to_datetime("2022-01-01"))

# Reduce 2022 data to 2022
observation_data_2022 = observation_data_2022[(observation_data_2022['time'].dt.year == 2022)]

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
    print(f"{i} of {len(JULES_output_data)}")
    for j in range(len(JULES_output_data[i])):

        # Convert PLC to daily max
        # Make a separate version of this to override the mean calculation.
        if(stress_indicator[i] == 'wp'):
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
    print(f"{i} of {len(JULES_output_data)}")
    # Setup variable to hold the combined data
    current_data_set = JULES_output_data[i][0]

    # Add and set value for the run year dimension
    current_data_set = current_data_set.assign_coords({'run_year':JULES_output_year[i][0]})

    for j in range(1, len(JULES_output_data[i])):
        tmp_data_set = JULES_output_data[i][j].assign_coords({'run_year':JULES_output_year[i][j]})

        current_data_set = concat([current_data_set, tmp_data_set], dim='run_year')

    JULES_output_data_combined.append(deepcopy(current_data_set))

# -- Calculate LE and GPP RMSE from observation for 2022 --
print("-- Calculate LE RMSE and R^2 for 2022 --")
for i in range(len(JULES_output_data)):

    num_years = len(JULES_output_data_combined[i].run_year.values)

    # Create 2d array of repeated observed LE to subtract from predicted for each year combination
    tmp_observed_qle = np.ones([num_years, len(observation_data_2022['LE'])])
    tmp_observed_gpp = np.ones([num_years, len(observation_data_2022['GPP'])])
    for j in range(num_years):
        tmp_observed_qle[j,:] = observation_data_2022['LE'].values
        tmp_observed_gpp[j,:] = observation_data_2022['GPP'].values

    start_date = observation_data_2022.time.values[0]
    end_date = observation_data_2022.time.values[-1]

    # Calculate difference from observation
    tmp_differences_LE = JULES_output_data_combined[i]['Qle'].sel(time=slice(start_date, end_date)).values - tmp_observed_qle
    tmp_differences_GPP = JULES_output_data_combined[i]['GPP'].sel(time=slice(start_date, end_date)).values - tmp_observed_qle

    # Calculate RMSE
    tmp_LE = np.sqrt(np.mean(np.square(tmp_differences_LE), axis=1))
    tmp_GPP = np.sqrt(np.mean(np.square(tmp_differences_GPP), axis=1))

    # Get RMSE and error
    LE_RMSE = np.quantile(tmp_LE, [0.5, 0.159, 0.841])
    GPP_RMSE = np.quantile(tmp_GPP, [0.5, 0.159, 0.841])

    print(f"{labels[i]} RMSE:/n"
          f"  LE : {LE_RMSE[0]} pm {LE_RMSE[2]-LE_RMSE[0]}, {LE_RMSE[1]-LE_RMSE[0]} Wm-2"
          f"  GPP: {GPP_RMSE[0]} pm {GPP_RMSE[2]-GPP_RMSE[0]}, {GPP_RMSE[1]-GPP_RMSE[0]}")

    # Calculate R^2
    ss_res = np.sum(np.square(tmp_differences_LE), axis=1)
    ss_tot = np.sum(np.square(tmp_observed_qle - np.mean(tmp_observed_qle, axis=1, keepdims=True)), axis=1)
    R_squared_LE = 1 - (ss_res / ss_tot)

    ss_res = np.sum(np.square(tmp_differences_GPP), axis=1)
    ss_tot = np.sum(np.square(tmp_observed_gpp - np.mean(tmp_observed_gpp, axis=1, keepdims=True)), axis=1)
    R_squared_GPP = 1 - (ss_res / ss_tot)

    R_squared_median_LE = np.quantile(R_squared_LE, [0.5, 0.159, 0.841])
    R_squared_median_GPP = np.quantile(R_squared_GPP, [0.5, 0.159, 0.841])
    print(f"{labels[i]} LE: R^2 = {R_squared_median_LE[0]} pm {R_squared_median_LE[2]-R_squared_median_LE[0]}, {R_squared_median_LE[1]-R_squared_median_LE[0]}")
    print(f"{labels[i]} GPP: R^2 = {R_squared_median_GPP[0]} pm {R_squared_median_GPP[2]-R_squared_median_GPP[0]}, {R_squared_median_GPP[1]-R_squared_median_GPP[0]}")

print("\n\n")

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

# -- Calculate maximum percentage difference in summer between runs --
if(calculate_percentage_differences):
    print("-- Calculate maximum percentage difference in summer between runs --")


    for i in range(1, len(JULES_output_data_combined)):
        for j in range(1,len(JULES_output_data_combined)):

            # Skip comparison of the same run
            if i == j :
                continue

            print(f" Comparing runs {i} ({labels_single_line[i]}) and {j} ({labels_single_line[j]})")

            for year in range(2021, 2024):
                print("  Calculating for year:", year)
                start_date = np.datetime64(f"{year}-01-01")
                end_date   = np.datetime64(f"{year}-12-31")
                run_1_data = JULES_output_data_combined[i].sel(time=slice(start_date, end_date))
                run_2_data = JULES_output_data_combined[j].sel(time=slice(start_date, end_date))

                diffs_gpp = run_1_data[gpp_key] - run_2_data[gpp_key]
                diffs_le  = run_1_data[latent_heat_key] - run_2_data[latent_heat_key]

                diffs_percent_gpp = (diffs_gpp / run_2_data[gpp_key]) * 100.0
                diffs_percent_le  = (diffs_le  / run_2_data[latent_heat_key]) * 100.0

                diffs_gpp_median = diffs_gpp.quantile(0.5, dim='run_year')
                diffs_le_median  = diffs_le.quantile (0.5, dim='run_year')

                diffs_percent_gpp_median = diffs_percent_gpp.quantile(0.5, dim='run_year')
                diffs_percent_le_median  = diffs_percent_le.quantile (0.5, dim='run_year')

                max_reduction_diff_gpp = np.nanmin(diffs_gpp_median.values)
                max_reduction_diff_le  = np.nanmin(diffs_le_median.values)

                max_reduction_percent_diff_gpp = np.nanmin(diffs_percent_gpp_median.values)
                max_reduction_percent_diff_le  = np.nanmin(diffs_percent_le_median.values)

                # estimate errors using bootstrap resampling
                bootstrap_diffs_gpp = []
                bootstrap_diffs_le  = []

                bootstrap_diffs_gpp_percent = []
                bootstrap_diffs_le_percent  = []

                for k in range(bootstrap_samples):
                    # Resample along the run_year dimension with replacement
                    sample_years = np.random.choice(run_1_data['run_year'].values,
                                                    size=len(run_1_data['run_year'].values),
                                                    replace=True)

                    diffs_gpp_sample = diffs_gpp.sel(run_year=sample_years)
                    diffs_le_sample  = diffs_le.sel(run_year=sample_years)

                    diffs_percent_gpp_sample = diffs_percent_gpp.sel(run_year=sample_years)
                    diffs_percent_le_sample  = diffs_percent_le.sel(run_year=sample_years)

                    diffs_gpp_sample_median = diffs_gpp_sample.quantile(0.5, dim='run_year')
                    diffs_le_sample_median  = diffs_le_sample.quantile (0.5, dim='run_year')

                    diffs_gpp_sample_percent_median = diffs_percent_gpp_sample.quantile(0.5, dim='run_year')
                    diffs_le_sample_percent_median  = diffs_percent_le_sample.quantile (0.5, dim='run_year')

                    bootstrap_diffs_gpp.append(np.nanmin(diffs_gpp_sample_median.values))
                    bootstrap_diffs_le.append(np.nanmin(diffs_le_sample_median.values))

                    bootstrap_diffs_gpp_percent.append(np.nanmin(diffs_gpp_sample_percent_median.values))
                    bootstrap_diffs_le_percent.append(np.nanmin(diffs_le_sample_percent_median.values))

                # Calculate 16th and 84th percentiles
                lower_bound_gpp = np.percentile(bootstrap_diffs_gpp, 16)
                upper_bound_gpp = np.percentile(bootstrap_diffs_gpp, 84)
                lower_bound_le  = np.percentile(bootstrap_diffs_le, 16)
                upper_bound_le  = np.percentile(bootstrap_diffs_le, 84)

                lower_bound_gpp_percent = np.percentile(bootstrap_diffs_gpp_percent, 16)
                upper_bound_gpp_percent = np.percentile(bootstrap_diffs_gpp_percent, 84)
                lower_bound_le_percent  = np.percentile(bootstrap_diffs_le_percent, 16)
                upper_bound_le_percent  = np.percentile(bootstrap_diffs_le_percent, 84)

                print(f"   Maximum reduction in GPP: {max_reduction_diff_gpp:.4} gC m-2 day-1, pm: +{upper_bound_gpp - max_reduction_diff_gpp:.1}, -{max_reduction_diff_gpp - lower_bound_gpp:.1}")
                print(f"   Maximum reduction in LE : {max_reduction_diff_le:.4} W m-2, pm: +{upper_bound_le - max_reduction_diff_le:.1}, -{max_reduction_diff_le - lower_bound_le:.1}")

                print(f"   Maximum percentage reduction in GPP: {max_reduction_percent_diff_gpp:.4} %, pm: +{upper_bound_gpp_percent - max_reduction_percent_diff_gpp:.1}, -{max_reduction_percent_diff_gpp - lower_bound_gpp_percent:.1}")
                print(f"   Maximum percentage reduction in LE : {max_reduction_percent_diff_le:.4} %, pm: +{upper_bound_le_percent - max_reduction_percent_diff_le:.1}, -{max_reduction_percent_diff_le - lower_bound_le_percent:.1}")

            print("")
        print("---")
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

inch = 2.54

fig.set_size_inches(39/inch, 22/inch)

for i in range(len(JULES_output_data_combined)):

    # Plot the GPP
    axs[0].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[gpp_key].values,
             label=labels[i], color=data_colours[i], linewidth=line_width)

    axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[gpp_key].values,
                        alpha=0.3, color=data_colours[i])

    # Plot the latent heat
    axs[1].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[latent_heat_key].values,
             label=labels[i], color=data_colours[i], linewidth=line_width)
    axs[1].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[latent_heat_key].values,
                        alpha=0.3, color=data_colours[i])

    # Plot water potentials
    if stress_indicator[i] == 'wp':
        # plot root water potential
        axs[2].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_root_key].values,
                    label=labels[i], color=data_colours[i], linestyle=':', linewidth=line_width)

        axs[2].plot(JULES_output_data_combined[i].time.values,
                 JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_leaf_key].values,
                 label=labels[i], color=data_colours[i], linewidth=line_width)
        axs[2].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[psi_leaf_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[psi_leaf_key].values,
                            alpha=0.3, color=data_colours[i])

    elif stress_indicator[i] == 'beta':
        # plot beta stress indicator as second y-axis
        ax2 = axs[2].twinx()
        ax2.plot(JULES_output_data_combined[i].time.values,
                 JULES_output_data_combined[i].quantile(0.5, dim='run_year')[beta_key].values,
                 label=labels[i], color=data_colours[i], linewidth=line_width)
        ax2.fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[beta_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[beta_key].values,
                        alpha=0.3, color=data_colours[i])



# Plot observation data
axs[0].plot(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
            observation_data_daily_50[gpp_key].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=line_width)
axs[0].plot(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
            observation_data_daily_50[gpp_key].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=line_width)
axs[0].fill_between(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
                    observation_data_daily_lower_percentile[gpp_key].values[:-1],
                    observation_data_daily_upper_percentile[gpp_key].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")
axs[0].fill_between(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
                    observation_data_daily_lower_percentile[gpp_key].values[:-1],
                    observation_data_daily_upper_percentile[gpp_key].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")
axs[0].plot(observation_data_2022.time.values,
            observation_data_2022[gpp_key].values,
            color="black", label="Observation 2022", linestyle='-', linewidth=line_width)

axs[1].plot(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
            observation_data_daily_50['LE'].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=line_width)
axs[1].plot(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
            observation_data_daily_50['LE'].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=line_width)
axs[1].plot(observation_data_2022.time.values,
            observation_data_2022['LE'].values,
            color="black", label="Observation 2022", linestyle='-', linewidth=line_width)
axs[1].fill_between(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
                    observation_data_daily_lower_percentile['LE'].values[:-1],
                    observation_data_daily_upper_percentile['LE'].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")
axs[1].fill_between(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
                    observation_data_daily_lower_percentile['LE'].values[:-1],
                    observation_data_daily_upper_percentile['LE'].values[:-1],
                    alpha=0.3, color="black", label=f"Observation {int(lower_percentile*100)}th-{int(upper_percentile*100)}th percentile")



# Format the plot
# Set x range
axs[0].set_xlim([np.datetime64("2021-01-01"), np.datetime64("2024-01-01")])

# Remove hspace
plt.subplots_adjust(hspace=0.0)

# Set labels
axs[2].set_xlabel("Time")
# Set y-axis labels
axs[0].set_ylabel('GPP\n($gC m^{-2} d^{-1}$)', **axis_txt)
axs[1].set_ylabel('Latent heat\n($W m^{-2}$)', **axis_txt)
axs[2].set_ylabel('Water potential\n($MPa$)', **axis_txt)

# Set beta y-axis label
if uses_beta_indicator:
    ax2.set_ylabel('$\\beta $ ($-$)', **axis_txt)

# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(len(JULES_output_data_combined)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], linewidth=line_width))

# Add the observation lines to the legend
legend_labels.append(f"Observation")
legend_lines.append(plt.Line2D([0], [0], color="black", linewidth=line_width))

legend = axs[0].legend(legend_lines, legend_labels, ncol=len(legend_labels), loc="upper left", frameon = False,
                       **legend_txt, bbox_to_anchor=(0.0, 1.4))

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
if uses_beta_indicator:
    ax2.tick_params(**tick_text)

# Adjust the margins
plt.subplots_adjust(left = 0.10, right=0.80, top=0.90, bottom=0.15)

# -- Save the plot --
plt.savefig("../plots/2022_and_two_normal_years/UK-Ham_2022_and_two_average_years_runs.png")

# -- Drop the last year --
axs[2].set_xlim([np.datetime64("2021-01-01"), np.datetime64("2023-01-01")])

# Remove the legend
legend.remove()

# Update the right hand margin now the legend is removed
plt.subplots_adjust(right=0.90)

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

axs[0].text(0.005, 0.855, '(a)', transform=axs[0].transAxes, **axis_txt)
axs[1].text(0.005, 0.855, '(b)', transform=axs[1].transAxes, **axis_txt)
axs[2].text(0.005, 0.70, '(c)', transform=axs[2].transAxes, **axis_txt)

plt.savefig("../plots/2022_and_two_normal_years/UK-Ham_2022_and_one_average_year_runs.png")
plt.close()

# -- Plot the PLC in a separate figure --
fig, axs = plt.subplots(figsize=(16,9))
for i in range(len(JULES_output_data_combined)):

    if stress_indicator[i] != 'wp':
        continue

    # Plot PLC
    axs.plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[PLC_key].values,
             label=labels[i], color=data_colours[i], linewidth=line_width)

    axs.fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[PLC_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[PLC_key].values,
                        alpha=0.3, color=data_colours[i])

# Format the plot
axs.xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs.xaxis.get_major_locator()))
current_x_ticks_labels = axs.get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs.set_xticklabels(current_x_ticks_labels, **axis_txt)

# set the x-axis label
axs.set_xlabel('')
text_instances = []
text_instances.append(plt.text(0.17, -0.1, 'Average year',
                               ha='center', va='top', transform=axs.transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.50, -0.1, '2022',
                               ha='center', va='top', transform=axs.transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.83, -0.1, 'Average year',
                               ha='center', va='top', transform=axs.transAxes, **axis_txt)
                      )

# Set the y-axis label
axs.set_ylabel('PLC (%)', **axis_txt)

# Set the tick parameters
axs.tick_params(**tick_text)

# Adjust the margins
plt.subplots_adjust(left = 0.10, right=0.95, top=0.95, bottom=0.15)

plt.savefig("../plots/2022_and_two_normal_years/UK-Ham_2022_and_two_average_years_PLC.png")

# Drop the last year
axs.set_xlim([np.datetime64("2021-01-01"), np.datetime64("2023-01-01")])

# Remove and re-add the text at the bottom of the plot
for txt in text_instances:
    txt.remove()
plt.text(0.25, -0.1, 'Average year', ha='center', va='top', transform=axs.transAxes, **axis_txt)
plt.text(0.75, -0.1, '2022', ha='center', va='top', transform=axs.transAxes, **axis_txt)

# Change x-axis ticks
# Set the x ticks to only show month
axs.xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs.xaxis.get_major_locator()))
current_x_ticks_labels = axs.get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs.set_xticklabels(current_x_ticks_labels, **axis_txt)

plt.savefig("../plots/2022_and_two_normal_years/UK-Ham_2022_and_one_average_year_PLC.png")
plt.close()

# Plot just GPP and LE for 2022
# -- Plot the data --
fig, axs = plt.subplots(2, figsize=figsize, sharex=True)


for i in range(len(JULES_output_data_combined)):

    # Plot the GPP
    axs[0].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[gpp_key].values,
             label=labels[i], color=data_colours[i])

    # Plot the latent heat
    axs[1].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[latent_heat_key].values,
             label=labels[i], color=data_colours[i])


# Plot observation data
axs[0].plot(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
            observation_data_daily_50[gpp_key].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)
axs[0].plot(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
            observation_data_daily_50[gpp_key].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)

axs[1].plot(pd.date_range("2021-01-01", "2021-12-31", freq='D'),
            observation_data_daily_50['LE'].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)
axs[1].plot(pd.date_range("2023-01-01", "2023-12-31", freq='D'),
            observation_data_daily_50['LE'].values[:-1],
            color="black", label="Observation median", linestyle='-', linewidth=2)
axs[1].plot(observation_data_2022.time.values,
            observation_data_2022['LE'].values,
            color="black", label="Observation 2022", linestyle='-', linewidth=2)



# Format the plot
# Set x range
axs[0].set_xlim([np.datetime64("2022-01-01"), np.datetime64("2023-01-01")])

# Remove hspace
plt.subplots_adjust(hspace=0.0)

# Set labels
axs[1].set_xlabel("Time")
# Set y-axis labels
axs[0].set_ylabel('GPP\n($gC m^{-2} d^{-1}$)', **axis_txt)
axs[1].set_ylabel('Latent heat\n($W m^{-2}$)', **axis_txt)


# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(1):# range(len(JULES_output_data_combined)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

# Add the observation lines to the legend
legend_labels.append(f"Observation")
legend_lines.append(plt.Line2D([0], [0], color="black", lw=2))

legend = axs[0].legend(legend_lines, legend_labels, ncol=1, loc="upper left", frameon = False,
                       **legend_txt, bbox_to_anchor=(0.80, 0.999))

# Set the x ticks to only show month
axs[1].xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs[1].xaxis.get_major_locator()))
current_x_ticks_labels = axs[1].get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs[1].set_xticklabels(current_x_ticks_labels, **axis_txt)

# set the x-axis label
axs[1].set_xlabel('')
text_instances = []

text_instances.append(plt.text(0.50, -0.21, '2022',
                               ha='center', va='top', transform=axs[1].transAxes, **axis_txt)
                      )

# Set the tick parameters
axs[0].tick_params(**tick_text)
axs[1].tick_params(**tick_text)

# Adjust the margins
plt.subplots_adjust(left = 0.10, right=0.95, top=0.90, bottom=0.15)

# -- Save the plot --
plt.savefig("../plots/2022_and_two_normal_years/UK-Ham_2022.png")