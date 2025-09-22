from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from input_handeling import run_input_handeling

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv)

# Load the observation data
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
start_date = start_date.astype('datetime64[Y]') + np.timedelta64(1, 'Y')
end_date = end_date.astype('datetime64[Y]')

# Apply rounding to data
print(f"Reducing data to range: {start_date} to {end_date}")
# Note we drop the last value as it is the first half hour of 2018
observation_data = observation_data.sel(time=slice(start_date, end_date)).isel(time=slice(None, -1))
for i in range(len(JULES_output_data)):
    JULES_output_data[i] = JULES_output_data[i].sel(time=slice(start_date, end_date)).isel(time=slice(None, -1))

# -- Resample the data to yearly totals --
tmp = observation_data.resample(time='1YE').sum()
tmp["LE"] = observation_data["LE"].resample(time='1YE').mean()
observation_data = tmp.copy()

for i in range(len(JULES_output_data)):
    tmp = JULES_output_data[i].resample(time='1YE').sum()
    tmp["Qle"] = JULES_output_data[i]["Qle"].resample(time='1YE').mean()
    JULES_output_data[i] = tmp.copy()

# Fix the year of the data. (The resample function sets the year to the end of the year)
observation_data['time'] = observation_data['time'] - np.timedelta64(1, 'Y').astype('timedelta64[ns]')
for i in range(len(JULES_output_data)):
    JULES_output_data[i]['time'] = JULES_output_data[i]['time'] - np.timedelta64(1, 'Y').astype('timedelta64[ns]')

# -- Plot the GPP and LE data --

fig, axs = plt.subplots(2, 1, sharex=True, sharey=False)

# Note we drop the last value as it is the sum of the empty year 2018
for i in range(len(JULES_output_data)):
    axs[0].plot(JULES_output_data[i].time.values, JULES_output_data[i]['GPP'].values,
                color=data_colours[i], label=labels[i], linewidth=4, marker = 'o')

    axs[1].plot(JULES_output_data[i].time.values, JULES_output_data[i]['Qle'].values,
                color=data_colours[i], label=labels[i], linewidth=4, marker = 'o')

axs[0].plot(observation_data.time.values, observation_data["GPP"].values,
            color=observation_colour, label='Observation', linewidth=4,
            marker = 'o', linestyle = observation_line_style)
axs[1].plot(observation_data.time.values, observation_data["LE"].values,
            color=observation_colour, label='Observation', linewidth=4,
            marker = 'o', linestyle = observation_line_style)

axs[1].set_xlabel("Year")
axs[0].set_ylabel("GPP (gC m-2 year-1)")
axs[1].set_ylabel("Average LE (W m-2)")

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

axs[0].legend(legend_lines, legend_labels, ncol=2, loc="upper left")

# General formatting
axs[0].set_title("Alice Holt GPP and LE outputs", fontsize=20)

plt.subplots_adjust(hspace=0.)
plt.gcf().set_size_inches(10, 6)

# Save the plot
plt.savefig("plots/Alice_Holt_annual_GPP_LE.png")
plt.close()