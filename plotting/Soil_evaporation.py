from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_mean, plot_daily_max
from xarray import open_dataset
from JULES_Plotting_and_Analysis.src.data_conversions.average_pfts import mean_pfts
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from input_handeling import run_input_handeling

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.nc"

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv)

# Load the JULES output data
JULES_output_data = []

# Load the JULES output files
for file in JULES_output_files:
    current_array = open_dataset(file)
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)
    JULES_output_data.append(current_array)

plc_key = "PLC_pft"

# Stress indicators
stress_indicator = ["beta",
                    "wp",
                    "wp",
                    "wp",
                    "wp",
                    "wp"]

# Load the observation data
observation_data = open_dataset(observation_file)
observation_data = observation_data.squeeze(dim=["x", "y"], drop=True)

# -- Convert to daily data --

# Convert the observation data to daily data
observation_data = observation_data.resample(time='1D').mean()
# Calculate the total daily rainfall
observation_data['Rainf'] = observation_data['Rainf']  # Convert from mm timestep-1 to mm day-1

for i in range(len(JULES_output_data)):
    print('Converting to daily data for file:', JULES_output_files[i])

    # Convert to daily data
    JULES_output_data[i] = JULES_output_data[i].resample(time='1D').mean()

    # Calculate the total daily GPP
    JULES_output_data[i]['GPP'] = JULES_output_data[i]['GPP'] * 1000 * 24 * 3600  # Convert from kg m-2 s-1 to g m-2 day-1

    # Calculate the total daily rainfall
    JULES_output_data[i]['Rainf'] = JULES_output_data[i]['Rainf']  # Convert from mm timestep-1 to mm day-1

    # Select the first PFT as the others are not used
    JULES_output_data[i] = JULES_output_data[i].sel(pft=0)

# -- Reduce observation data to simulated period --
observation_data = observation_data.sel(time=JULES_output_data[0]['time'])

# Calculate the days since the last rainfall event
def calculate_days_since_rain(data, time_key='time', rain_key='Rainf'):
    """
    Calculate the number of days since the last rainfall event.

    Parameters:
    - data: xarray Dataset containing rainfall data.
    - time_key: Key for the time dimension.
    - rain_key: Key for the rainfall variable.

    Returns:
    - days_since_rain: Array of days since the last rainfall event.
    """
    days_since_rain = np.zeros(len(data[time_key]))
    counter = 0
    for j in range(len(data[time_key])):
        if(data[rain_key].values[j] > 0):
            counter = 0
        else:
            counter += 1
        days_since_rain[j] = counter
    return days_since_rain

# Calculate the days since the last rainfall event for the observation data
days_since_rain_obs = calculate_days_since_rain(observation_data, time_key='time', rain_key='Rainf')

observation_data['days_since_rain'] = days_since_rain_obs

print("Time since rain for file:", observation_file)
print(observation_data['days_since_rain'].values)
print(int(observation_data['days_since_rain'].max().values))

max_days_since_rain = int(observation_data['days_since_rain'].max().values)
max_rain = observation_data['Rainf'].max().values

rescale = max_rain / max_days_since_rain

# Plot rainfall per day
plt.plot(observation_data['time'].values, observation_data['Rainf'].values, label='Rainfall')
plt.plot(observation_data['time'].values, observation_data['days_since_rain'].values * rescale, label='Days since rain')
plt.xlim(np.datetime64("2011-01-01"), np.datetime64("2018-01-01"))
plt.xlabel('Time')
plt.ylabel('Rainfall (mm/day) / Days since rain')
#plt.yscale('log')
plt.legend()
plt.show()

plt.hist(observation_data['days_since_rain'].values, bins = int(observation_data['days_since_rain'].max().values) + 1)
plt.show()

for i in range(len(JULES_output_data)):
    print("\nCalculating time since rain for file:", JULES_output_files[i])

    days_since_rain = calculate_days_since_rain(JULES_output_data[i], time_key='time', rain_key='precip')

    JULES_output_data[i]['days_since_rain'] = days_since_rain

    print("Time since rain for file:", JULES_output_files[i])
    print(JULES_output_data[i]['days_since_rain'].values)
    print(int(JULES_output_data[i]['days_since_rain'].max().values))

    max_days_since_rain = int(JULES_output_data[i]['days_since_rain'].max().values)
    max_rain = JULES_output_data[i]['Rainf'].max().values

    rescale = max_rain / max_days_since_rain

    # Plot rainfall per day
    plt.plot(JULES_output_data[i]['time'].values, JULES_output_data[i]['precip'].values, label='Rainfall')
    plt.plot(JULES_output_data[i]['time'].values, JULES_output_data[i]['days_since_rain'].values * rescale, label='Days since rain')
    plt.xlabel('Time')
    plt.ylabel('Rainfall (mm/day) / Days since rain')
    #plt.yscale('log')
    plt.legend()
    plt.show()

    plt.hist(JULES_output_data[i]['days_since_rain'].values, bins = int(JULES_output_data[i]['days_since_rain'].max().values) + 1)
    plt.show()

    plt.plot(observation_data['time'].values, observation_data['Rainf'].values - JULES_output_data[i]['precip'].values, label='Days since rain')
    plt.show()

    exit()