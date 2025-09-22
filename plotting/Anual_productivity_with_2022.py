from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import sys
from input_handeling import run_input_handeling

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv)

# Load the model data
JULES_output_data = []

# Load the JULES output files
for file in JULES_output_files:
    current_array = open_dataset(file)

    # Remove redundant dimensions
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)

    # reduce to GPP and Latent energy
    current_array = current_array[['GPP', 'Qle']]

    # Add to list of run data
    JULES_output_data.append(current_array)

# Load the model data for 2022
JULES_output_data_2022 = []

# Load the JULES output files
for file in JULES_output_files_2022:
    current_array = open_dataset(file)

    # Remove redundant dimensions
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)

    # reduce to GPP and Latent energy
    current_array = current_array[['GPP', 'Qle']]

    # Add to list of run data
    JULES_output_data_2022.append(current_array)

# Labels for the JULES output files
labels = ["JULES",
          "profit_max",
          "SOX",
          "Impairment kmax",
          "Impairment whole trunk",
          "Experimental run"]

# Colours for the JULES output files
data_colours = ["blue",
                "red",
                "green",
                "purple",
                "orange",
                "black"]

observation_colour = "black"
observation_line_style = "-."

# Load the observation data
observation_data = pd.read_csv(observation_file)

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['time'])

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

for i in range(len(JULES_output_data_2022)):
    timestep = JULES_output_data_2022[0].time.values[1] - JULES_output_data_2022[0].time.values[0]
    timestep = timestep.astype('timedelta64[s]').astype(int)
    JULES_output_data_2022[i]['GPP'] = JULES_output_data_2022[i]['GPP'] * 1000 * timestep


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
start_date_2022 = max([data.time.values[0] for data in JULES_output_data_2022])
end_date_2022 = min([data.time.values[-1] for data in JULES_output_data_2022])

# Round the start date up and end date down to the nearest year
start_date = start_date.astype('datetime64[Y]') + np.timedelta64(1, 'Y')
end_date = end_date.astype('datetime64[Y]')
start_date_2022 = start_date_2022.astype('datetime64[Y]')
end_date_2022 = end_date_2022.astype('datetime64[Y]')

# Apply rounding to data
print(f"Reducing data to range: {start_date} to {end_date}")
print(f"Reducing 2022 data to range: {start_date_2022} to {end_date_2022}")
# Note we drop the last value as it is the first half hour of 2018 or 2023
observation_data = observation_data.sel(time=slice(start_date, end_date)).isel(time=slice(None, -1))
for i in range(len(JULES_output_data)):
    JULES_output_data[i] = JULES_output_data[i].sel(time=slice(start_date, end_date)).isel(time=slice(None, -1))
for i in range(len(JULES_output_data_2022)):
    JULES_output_data_2022[i] = JULES_output_data_2022[i].sel(time=slice(start_date_2022, end_date_2022)).isel(time=slice(None, -1))

# -- Resample the data to yearly totals --
tmp = observation_data.resample(time='1YE').sum()
tmp["LE"] = observation_data["LE"].resample(time='1YE').mean()
observation_data = tmp.copy()

# resample the JULES data
for i in range(len(JULES_output_data)):
    tmp = JULES_output_data[i].resample(time='1YE').sum()
    tmp["Qle"] = JULES_output_data[i]["Qle"].resample(time='1YE').mean()
    JULES_output_data[i] = tmp.copy()

# resample the JULES data for 2022
for i in range(len(JULES_output_data_2022)):
    tmp = JULES_output_data_2022[i].resample(time='1YE').sum()
    tmp["Qle"] = JULES_output_data_2022[i]["Qle"].resample(time='1YE').mean()
    JULES_output_data_2022[i] = tmp.copy()

# Fix the year of the data. (The resample function sets the year to the end of the year)
observation_data['time'] = observation_data['time'] - np.timedelta64(1, 'Y').astype('timedelta64[ns]')
for i in range(len(JULES_output_data)):
    JULES_output_data[i]['time'] = JULES_output_data[i]['time'] - np.timedelta64(1, 'Y').astype('timedelta64[ns]')
for i in range(len(JULES_output_data_2022)):
    JULES_output_data_2022[i]['time'] = JULES_output_data_2022[i]['time'] - np.timedelta64(1, 'Y').astype('timedelta64[ns]')

# -- Plot the GPP and LE data --

fig, axs = plt.subplots(2, 2,
                        sharex='col', sharey='row',
                        width_ratios=[end_date.astype(int)      - start_date.astype(int),
                                      end_date_2022.astype(int) - start_date_2022.astype(int)])

# Note we drop the last value as it is the sum of the empty year 2018
for i in range(len(JULES_output_data)):
    axs[0,0].plot(JULES_output_data[i].time.values, JULES_output_data[i]['GPP'].values,
                color=data_colours[i], label=labels[i], linewidth=4, marker = 'o')

    axs[1,0].plot(JULES_output_data[i].time.values, JULES_output_data[i]['Qle'].values,
                color=data_colours[i], label=labels[i], linewidth=4, marker = 'o')

for i in range(len(JULES_output_data_2022)):
    axs[0,1].plot(JULES_output_data_2022[i].time.values, JULES_output_data_2022[i]['GPP'].values,
                color=data_colours[i], label=labels[i], linewidth=4, marker = 'o', linestyle = '--')

    axs[1,1].plot(JULES_output_data_2022[i].time.values, JULES_output_data_2022[i]['Qle'].values,
                color=data_colours[i], label=labels[i], linewidth=4, marker = 'o', linestyle = '--')

axs[0,0].plot(observation_data.time.values, observation_data["GPP"].values,
            color=observation_colour, label='Observation', linewidth=4,
            marker = 'o', linestyle = observation_line_style)
axs[1,0].plot(observation_data.time.values, observation_data["LE"].values,
            color=observation_colour, label='Observation', linewidth=4,
            marker = 'o', linestyle = observation_line_style)

axs[1,0].set_xlabel("Year")
axs[0,0].set_ylabel("GPP (gC m-2 year-1)")
axs[1,0].set_ylabel("Average LE (W m-2)")

# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the observation line to the legend
legend_labels.append("Observation")
legend_lines.append(plt.Line2D([0], [0],
                               color=observation_colour,
                               lw=2,
                               linestyle=observation_line_style))

# Add the data lines to the legend
for i in range(len(JULES_output_data)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

axs[0,0].legend(legend_lines, legend_labels, ncol=2, loc="upper left")

# Format the x-axis ticks for the 2022 year
years = mdates.YearLocator()   # every year
years_2022 = mdates.YearLocator()   # every year
years_fmt = mdates.DateFormatter('%Y')

axs[1,0].xaxis.set_major_locator(years)
axs[1,0].xaxis.set_major_formatter(years_fmt)
axs[1,1].xaxis.set_major_locator(years_2022)
axs[1,1].xaxis.set_major_formatter(years_fmt)

axs[1,1].set_xlim(start_date_2022 - np.timedelta64(6, 'M'), end_date_2022 - np.timedelta64(6, 'M'))

# General formatting
axs[0,0].set_title("Alice Holt GPP and LE outputs", fontsize=20)

plt.subplots_adjust(hspace=0., wspace=0.)
plt.gcf().set_size_inches(10, 6)

# Save the plot
plt.savefig("plots/Alice_Holt_annual_GPP_LE_with_2022.png")
plt.close()