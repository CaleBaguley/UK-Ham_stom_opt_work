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
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv)

# Plot the flux data in groups of year_grouping years
year_grouping = [1,3,4]

smoothing = 30

# Load the observation data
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

smoothing = 30
plc_key = "PLC_pft"

# Load the observation data
JULES_output_data = []

# Load the JULES output files
for file in JULES_output_files:
    current_array = open_dataset(file)
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)
    JULES_output_data.append(current_array)


# Stress indicators
stress_indicator = ["beta",
                    "wp",
                    "wp",
                    "wp",
                    "wp",
                    "wp"]

# Load the observation data
observation_data = pd.read_csv(observation_file)

observation_data = observation_data.rename(columns={"time": "DateTime"})

# Reduce to key observation data
observation_data = observation_data[["DateTime", "GPP", "LE"]]

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['DateTime'])

# Convert to xarray
observation_data = observation_data.set_index('time')
observation_data = observation_data.to_xarray()

# -- Calculate the mean plc --
for i in range(len(JULES_output_data)):
    # Plc only aplies when using water potential as a stress indicator
    if(stress_indicator[i] == "wp"):
        # Combine the PFTs to a mean value
        #JULES_output_data[i] = mean_pfts(JULES_output_data[i], plc_key)
        JULES_output_data[i] = JULES_output_data[i].sel(pft=0)
        # Take the PLC of the first PFT
        JULES_output_data[i][plc_key + "_mean"] = JULES_output_data[i][plc_key]
# -- Plot the flux data --
print("Plotting flux data...")
fig, axs = plot_flux_data(JULES_output_data,
                          observation_data,
                          labels,
                          title="UK-Ham",
                          smoothing=smoothing,
                          smoothing_type='mean',
                          data_colours=data_colours,
                          observation_colours="black",
                          stress_indicator=stress_indicator,
                          gpp_key="GPP",
                          latent_heat_key="Qle",
                          beta_key = "fsmc_gb",
                          observation_gpp_key = "GPP",
                          observation_latent_heat_key = "LE",
                          observation_line_style = "-.",
                          observation_line_width = 3.,
                          additional_sub_plots = 6)

# -- Plot the water potential on the soil layers --
print("Adding water potential data to the plot...")
for i in range(0, len(JULES_output_data)):
    if(stress_indicator[i] == "wp"):
        for j in range(0,6):
            plot_daily_mean(JULES_output_data[i].sel(soil=j),
                            "soil_wp",
                            smoothing=smoothing,
                            axs = axs[3 + j],
                            c=data_colours[i],
                            label=labels[i])

# Add -1.5 MPa minimum water potential line
for j in range(0,6):
    axs[3 + j].axhline(y=-3.0, color='black', linestyle='--', linewidth=1.5, label='-1.5 MPa threshold', zorder=0)

# -- Format and save the plot --

# Set y-axis labels
axs[0].set_ylabel('GPP\n (gC $m^{-2}$ day$^{-1}$)')
axs[1].set_ylabel('Latent heat\n (W $m^{-2}$)')
axs[2].set_ylabel('leaf water\n potential\n (MPa)')
for j in range(0,6):
    axs[3 + j].set_ylabel(f'Soil water\n potential\n layer {j+1}\n (MPa)')

# Get start and end of th plot
run_start_date = JULES_output_data[0].time.values[0].astype('datetime64[Y]')
run_end_date = JULES_output_data[0].time.values[-1].astype('datetime64[Y]') + np.timedelta64(1, 'Y')

# Set the x-axis range
axs[0].set_xlim(run_start_date, run_end_date - np.timedelta64(1, 'Y'))

print(f"Saving plot to 'plots/Soil_wp_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}.png'")
plt.savefig(f"plots/Soil_wp_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}.png")

for year_grouping_size in year_grouping:

    # Check the output folder exists. If not create it.
    if(not os.path.exists(f'plots/{year_grouping_size}_year_plots/Soil_wp/')):
        os.makedirs(f'plots/{year_grouping_size}_year_plots/Soil_wp/')


    # Only plot subsets of the data if there are more than years_grouping years of data
    if(run_end_date - run_start_date > np.timedelta64(year_grouping_size, 'Y')):
        print(f'Plotting in chunks of {year_grouping_size} years...')

        # Find the number of date ranges we need to plot
        n_iters = (run_end_date - np.timedelta64(year_grouping_size, 'Y') - run_start_date)
        n_iters = n_iters.astype(int)

        for j in range(n_iters):
            start_date = run_start_date + np.timedelta64(j, 'Y')
            end_date = start_date + np.timedelta64(year_grouping_size, 'Y')

            print(f'Plotting {start_date} to {end_date}...')

            axs[0].set_xlim(start_date, end_date)

            plt.savefig(f'plots/{year_grouping_size}_year_plots/Soil_wp/UK-Ham_{start_date}_{end_date}_PLC.png')

plt.close()