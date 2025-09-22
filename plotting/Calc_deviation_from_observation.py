from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
import pandas as pd
import numpy as np
import sklearn.metrics as metrics
import scipy.stats as stats
import copy as cp
import sys
from input_handeling import run_input_handeling

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv)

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
observation_data = observation_data.rename(columns={"time": "DateTime"})

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['DateTime'])

# Reduce to key observation data
observation_data = observation_data[["time", "GPP", "LE"]]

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
observation_data["GPP"] = observation_data["GPP"] * 1e-6 * 12.01 * timestep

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
daily_observation_data["LE"] = observation_data["LE"].resample(time='1D').mean()

for i in range(len(JULES_output_data)):
    tmp = JULES_output_data[i].resample(time='1D').sum()
    tmp["Qle"] = JULES_output_data[i]["Qle"].resample(time='1D').mean()
    JULES_output_data[i] = tmp

# -- Calcuate the quarterly R^2 and RMSE values --
print("Calculating quarterly results...")

# Make data frames to hold the results
quarterly_results = pd.DataFrame(columns=["year", "quarter"])

# Set up the year and quarter columns
quarterly_results["year"] = pd.date_range(start=start_date, end=end_date, freq='1YE').year.repeat(4)
quarterly_results["quarter"] = [1 + i % 4 for i in range(len(quarterly_results["year"]))]

def Calc_deviation_metrics(JULES_output_data, observation_data, labels, target_df , resample_time='1YE'):

    # Divide the observational data into quarters
    seperated_observation_data = observation_data.resample(time=resample_time)

    subset_labels = seperated_observation_data.groups.keys()

    # Setup numpy arrays to hold the RMSE and r2 values
    GPP_RMSE = np.zeros(len(subset_labels))
    LE_RMSE  = np.zeros(len(subset_labels))
    GPP_r2   = np.zeros(len(subset_labels))
    LE_r2    = np.zeros(len(subset_labels))
    GPP_r    = np.zeros(len(subset_labels))
    LE_r     = np.zeros(len(subset_labels))
    GPP_r_p = np.zeros(len(subset_labels))
    LE_r_p  = np.zeros(len(subset_labels))


    # Calculate the quarterly values
    for i in range(len(JULES_output_data)):
        print(f"Calculating results for {labels[i]}...")

        # Divide the current JULES output data into year quarters
        seperated_JULES_output_data = JULES_output_data[i].resample(time=resample_time)

        for j, current in enumerate(subset_labels):
            # Calculate the RMSE values
            GPP_RMSE[j] = metrics.root_mean_squared_error(seperated_JULES_output_data[current]["GPP"].values,
                                                          seperated_observation_data[current]["GPP"].values
                                                          )
            LE_RMSE[j] = metrics.root_mean_squared_error(seperated_JULES_output_data[current]["Qle"].values,
                                                         seperated_observation_data[current]["LE"].values
                                                         )

            # Calculate the r^2 values
            GPP_r2[j] = metrics.r2_score(seperated_observation_data[current]["GPP"].values,
                                         seperated_JULES_output_data[current]["GPP"].values
                                         )
            LE_r2[j] = metrics.r2_score(seperated_observation_data[current]["LE"].values,
                                        seperated_JULES_output_data[current]["Qle"].values
                                        )

            # Calculate the r values
            tmp = stats.pearsonr(seperated_observation_data[current]["GPP"].values,
                                 seperated_JULES_output_data[current]["GPP"].values
                                 )
            GPP_r[j] = tmp.statistic
            GPP_r_p[j] = tmp.pvalue

            tmp = stats.pearsonr(seperated_observation_data[current]["LE"].values,
                                 seperated_JULES_output_data[current]["Qle"].values
                                 )
            LE_r[j] = tmp.statistic
            LE_r_p[j] = tmp.pvalue

        target_df[f"{labels[i]}_GPP_RMSE"] = cp.deepcopy(GPP_RMSE)
        target_df[f"{labels[i]}_LE_RMSE"]  = cp.deepcopy(LE_RMSE)
        target_df[f"{labels[i]}_GPP_r2"]   = cp.deepcopy(GPP_r2)
        target_df[f"{labels[i]}_LE_r2"]    = cp.deepcopy(LE_r2)
        target_df[f"{labels[i]}_GPP_r"]    = cp.deepcopy(GPP_r)
        target_df[f"{labels[i]}_LE_r"]     = cp.deepcopy(LE_r)
        target_df[f"{labels[i]}_GPP_r_p_value"] = cp.deepcopy(GPP_r_p)
        target_df[f"{labels[i]}_LE_r_p_value"]  = cp.deepcopy(LE_r_p)

    return target_df

quarterly_results = Calc_deviation_metrics(JULES_output_data,
                                           daily_observation_data,
                                           labels,
                                           quarterly_results,
                                           resample_time='1QE')

print("Saving quarterly results...")
quarterly_results.to_csv("quarterly_evaluation_results.csv")

# -- Calcuate the yearly R^2 and RMSE values --
print("Calculating yearly results...")

# Make data frames to hold the results
yearly_results = pd.DataFrame(columns=["year"])

# Set up the year column
yearly_results["year"] = pd.date_range(start=start_date, end=end_date, freq='1YE').year

yearly_results = Calc_deviation_metrics(JULES_output_data,
                                        daily_observation_data,
                                        labels,
                                        yearly_results,
                                        resample_time='1YE')

print("Saving yearly results...")
yearly_results.to_csv("yearly_evaluation_results.csv")