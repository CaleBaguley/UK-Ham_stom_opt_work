from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sklearn.metrics as metrics
import os
import sys
import copy as cp

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data.csv"

calculate_experimental_run = True

# allow input argument to turn off the experimental run
if(len(sys.argv) > 1):
    if(sys.argv[1] == "False"):
        calculate_experimental_run = False
    elif(sys.argv[1] == "True"):
        calculate_experimental_run = True
    else:
        print("Invalid argument. Please provide a boolean argument.")
        exit()

# JULES output files
JULES_output_files = ["../outputs/Base_JULES/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/stom_opt_profit_max/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/stom_opt_sox/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/impairment_kmax/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/impairment_whole_trunk/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/experimental_run/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"]

# Drop the experimental run
if(not calculate_experimental_run):
    JULES_output_files = JULES_output_files[:-1]

# Labels for the JULES output files
labels = ["JULES",
          "profit_max",
          "SOX",
          "Impairment kmax",
          "Impairment whole trunk",
          "Experimental run"]

# Load the JULES output files
JULES_output_data = []
for file in JULES_output_files:
    current_array = open_dataset(file)

    # Remove redundant dimensions
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)

    # reduce to GPP and LE
    current_array = current_array[['GPP', 'Qle']]

    # Add to list of run data
    JULES_output_data.append(current_array)

# Load the observation data
observation_data = pd.read_csv(observation_file)

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['DateTime'])

# Reduce to key observation data
observation_data = observation_data[["time", "GPP_uStar_f", "LE_uStar_f"]]

# Convert to xarray
observation_data = observation_data.set_index('time')
observation_data = observation_data.to_xarray()

# -- Convert the units of the data --
# Convert JULES GPP data units from kgC m-2 s-1 to gC m-2 timestep-1
# kg -> g: * 1000
# s-1 -> timestep-1: * timestep
for i in range(len(JULES_output_data)):
    timestep = JULES_output_data[0].time.values[1] - JULES_output_data[0].time.values[0]
    timestep = timestep.astype('timedelta64[s]').astype(int)
    JULES_output_data[i]['GPP'] = JULES_output_data[i]['GPP'] * 1000 * timestep


# Convert observed GPP data units from umol m-2 s-1 to gC m-2 timestep-1
# umol -> mol: * 1e-6
# molC -> gC: * 12.01
# s-1 -> timestep-1: * timestep
timestep = observation_data.time.values[1] - observation_data.time.values[0]
timestep = timestep.astype('timedelta64[s]').astype(int)
observation_data["GPP_uStar_f"] = observation_data["GPP_uStar_f"] * 1e-6 * 12.01 * timestep

# -- Reduce data range to the same period --
# Find the latest start date and the earliest end date
start_date = max([data.time.values[0] for data in JULES_output_data])
end_date = min([data.time.values[-1] for data in JULES_output_data])

# Round the start date up and end date down to the nearest year
start_date = (start_date.astype('datetime64[Y]') + np.timedelta64(1, 'Y'))
end_date = end_date.astype('datetime64[Y]')

# Apply rounding to data
print(f"Reducing data to range: {start_date} to {end_date}")
observation_data = observation_data.sel(time=slice(start_date, end_date))

# Drop the last entry from the observation data since we are only interested in full years
observation_data = observation_data.isel(time=slice(None, -1))

# Apply rounding to JULES data
for i in range(len(JULES_output_data)):
    JULES_output_data[i] = JULES_output_data[i].sel(time=slice(start_date, end_date))
    JULES_output_data[i] = JULES_output_data[i].isel(time=slice(None, -1))

# -- Convert to daily GPP and LE --
daily_observation_data = observation_data.resample(time='1D').sum()
daily_observation_data["LE_uStar_f"] = observation_data["LE_uStar_f"].resample(time='1D').mean()

for i in range(len(JULES_output_data)):
    tmp = JULES_output_data[i].resample(time='1D').sum()
    tmp["Qle"] = JULES_output_data[i]["Qle"].resample(time='1D').mean()
    JULES_output_data[i] = tmp

# -- Plot the data --
def plot_flux_data(observation_values, prediction_values, title,
                   save_file, label):
    fig, axs = plt.subplots(2, 2, figsize=(10, 10),
                            # sharex=True, sharey=True,
                            gridspec_kw={'hspace': 0.1, 'wspace': 0.1},
                            width_ratios=[2, 1], height_ratios=[1, 2])

    # Plot one to one line
    axs[1, 0].axline((0, 0), slope=1, color='black', linestyle='--')

    # Plot the LE data
    axs[1, 0].scatter(observation_values,
                      prediction_values,
                      alpha=0.5, edgecolors='none')

    # Set the limits to be equal
    x_lim = axs[1, 0].get_xlim()
    y_lim = axs[1, 0].get_ylim()

    lims = [np.min([x_lim[0], y_lim[0]]), np.max([x_lim[1], y_lim[1]])]
    axs[1, 0].set_xlim(lims)
    axs[0, 0].set_xlim(lims)
    axs[1, 0].set_ylim(lims)
    axs[1, 1].set_ylim(lims)

    # Plot histogram of the LE data
    axs[0, 0].hist(observation_values, bins=np.linspace(lims[0], lims[1], 50))
    axs[1, 1].hist(prediction_values,  bins=np.linspace(lims[0], lims[1], 50), orientation='horizontal')

    # Plot the means of the two data sets
    axs[1, 0].axvline(np.mean(observation_values), color='black', linestyle='--')
    axs[0, 0].axvline(np.mean(observation_values), color='black', linestyle='--')
    axs[1, 0].axhline(np.mean(prediction_values), color='black', linestyle='--')
    axs[1, 1].axhline(np.mean(prediction_values), color='black', linestyle='--')



    # Format plot
    fig.suptitle(title)
    axs[1, 0].set_xlabel("Observation LE")
    axs[1, 0].set_ylabel(f"{label} LE")
    plt.savefig(save_file)
    plt.close()

if(not os.path.exists(f'plots/r2_investigation/')):
    os.makedirs(f'plots/r2_investigation/')

for i in range(len(JULES_output_data)):
    GPP_r2_whole_run = metrics.r2_score(daily_observation_data["GPP_uStar_f"].values,
                                        JULES_output_data[i]["GPP"].values
                                        )

    LE_r2_whole_run = metrics.r2_score(daily_observation_data["LE_uStar_f"].values,
                                       JULES_output_data[i]["Qle"].values
                                      )

    plot_flux_data(daily_observation_data["GPP_uStar_f"].values,
                   JULES_output_data[i]["GPP"].values,
                   f"{labels[i]} GPP scatter plot\nR2 = {GPP_r2_whole_run}",
                   f"plots/r2_investigation/GPP_scatter_{labels[i]}.png",
                   labels[i])

    plot_flux_data(daily_observation_data["LE_uStar_f"].values,
                   JULES_output_data[i]["Qle"].values,
                   f"{labels[i]} LE scatter plot\nR2 = {LE_r2_whole_run}",
                   f"plots/r2_investigation/LE_scatter_{labels[i]}.png",
                   labels[i])

# -- Calcuate the quarterly R^2 and RMSE values --
print("Calculating quarterly results...")

# Make data frames to hold the results
quarterly_results = pd.DataFrame(columns=["year", "quarter"])

# Set up the year and quarter columns
quarterly_results["year"] = pd.date_range(start=start_date, end=end_date, freq='1YE').year.repeat(4)
quarterly_results["quarter"] = [1 + i % 4 for i in range(len(quarterly_results["year"]))]

# Divide the observational data into quarters
quarterly_observation_data = daily_observation_data.resample(time='1QE')
quarter_labels = quarterly_observation_data.groups.keys()

# Setup numpy arrays to hold the RMSE and r2 values
GPP_r2   = np.zeros(len(quarter_labels))
LE_r2    = np.zeros(len(quarter_labels))

# Check output folder exists
if(not os.path.exists(f'plots/r2_investigation/quarterly/')):
    os.makedirs(f'plots/r2_investigation/quarterly/')

# Calculate the quarterly values
for i in range(len(JULES_output_data)):
    print(f"Calculating results for {labels[i]}...")

    # Divide the current JULES output data into year quarters
    quarterly_JULES_output_data = JULES_output_data[i].resample(time='1QE')

    for j, current in enumerate(quarter_labels):
        # Calculate the r^2 values
        GPP_r2[j] = metrics.r2_score(quarterly_observation_data[current]["GPP_uStar_f"].values,
                                     quarterly_JULES_output_data[current]["GPP"].values
                                     )
        LE_r2[j] = metrics.r2_score(quarterly_observation_data[current]["LE_uStar_f"].values,
                                    quarterly_JULES_output_data[current]["Qle"].values
                                    )

        # Check output folder exists
        if(not os.path.exists(f'plots/r2_investigation/quarterly/{labels[i]}/')):
            os.makedirs(f'plots/r2_investigation/quarterly/{labels[i]}/')
        if(not os.path.exists(f'plots/r2_investigation/quarterly/{labels[i]}/GPP/')):
            os.makedirs(f'plots/r2_investigation/quarterly/{labels[i]}/GPP/')
        if(not os.path.exists(f'plots/r2_investigation/quarterly/{labels[i]}/LE/')):
            os.makedirs(f'plots/r2_investigation/quarterly/{labels[i]}/LE/')

        plot_flux_data(quarterly_observation_data[current]["GPP_uStar_f"].values,
                       quarterly_JULES_output_data[current]["GPP"].values,
                       f"{labels[i]} GPP scatter plot for {quarterly_results['year'][j]} Q{quarterly_results['quarter'][j]}\n R2 = {GPP_r2[j]}",
                       f"plots/r2_investigation/quarterly/{labels[i]}/GPP/GPP_scatter_{labels[i]}_{quarterly_results['year'][j]}_Q{quarterly_results['quarter'][j]}.png",
                       labels[i])

        plot_flux_data(quarterly_observation_data[current]["LE_uStar_f"].values,
                       quarterly_JULES_output_data[current]["Qle"].values,
                       f"{labels[i]} LE scatter plot for {quarterly_results['year'][j]} Q{quarterly_results['quarter'][j]}\n R2 = {LE_r2[j]}",
                       f"plots/r2_investigation/quarterly/{labels[i]}/LE/LE_scatter_{labels[i]}_{quarterly_results['year'][j]}_Q{quarterly_results['quarter'][j]}.png",
                       labels[i])


# -- Calcuate the yearly R^2 and RMSE values --
print("Calculating yearly results...")

# Make data frames to hold the results
yearly_results = pd.DataFrame(columns=["year"])

# Set up the year column
yearly_results["year"] = pd.date_range(start=start_date, end=end_date, freq='1YE').year

# Divide the observational data into quarters
yearly_observation_data = daily_observation_data.resample(time='1YE')
yearly_labels = yearly_observation_data.groups.keys()

# Setup numpy arrays to hold the RMSE and r2 values
GPP_r2   = np.zeros(len(yearly_labels))
LE_r2    = np.zeros(len(yearly_labels))

# Calculate the yearly values
for i in range(len(JULES_output_data)):
    print(f"Calculating results for {labels[i]}...")

    # Divide the current JULES output data into year quarters
    yearly_JULES_output_data = JULES_output_data[i].resample(time='1YE')

    for j, current in enumerate(yearly_labels):
        # Calculate the r^2 values
        GPP_r2[j] = metrics.r2_score(yearly_observation_data[current]["GPP_uStar_f"].values,
                                     yearly_JULES_output_data[current]["GPP"].values
                                     )
        LE_r2[j] = metrics.r2_score(yearly_observation_data[current]["LE_uStar_f"].values,
                                    yearly_JULES_output_data[current]["Qle"].values
                                    )

        # Check output folder exists
        if(not os.path.exists(f'plots/r2_investigation/yearly/{labels[i]}/')):
            os.makedirs(f'plots/r2_investigation/yearly/{labels[i]}/')
        if (not os.path.exists(f'plots/r2_investigation/yearly/{labels[i]}/GPP/')):
            os.makedirs(f'plots/r2_investigation/yearly/{labels[i]}/GPP/')
        if (not os.path.exists(f'plots/r2_investigation/yearly/{labels[i]}/LE/')):
            os.makedirs(f'plots/r2_investigation/yearly/{labels[i]}/LE/')

        plot_flux_data(yearly_observation_data[current]["GPP_uStar_f"].values,
                       yearly_JULES_output_data[current]["GPP"].values,
                       f"{labels[i]} GPP scatter plot for {yearly_results['year'][j]}\n R2 = {GPP_r2[j]}",
                       f"plots/r2_investigation/yearly/{labels[i]}/GPP/GPP_scatter_{labels[i]}_{yearly_results['year'][j]}.png",
                       labels[i])

        plot_flux_data(yearly_observation_data[current]["LE_uStar_f"].values,
                       yearly_JULES_output_data[current]["Qle"].values,
                       f"{labels[i]} LE scatter plot for {yearly_results['year'][j]}\n R2 = {LE_r2[j]}",
                       f"plots/r2_investigation/yearly/{labels[i]}/LE/LE_scatter_{labels[i]}_{yearly_results['year'][j]}.png",
                       labels[i])