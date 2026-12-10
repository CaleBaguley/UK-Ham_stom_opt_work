from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_mean
from xarray import open_dataset
from JULES_Plotting_and_Analysis.src.data_conversions.average_pfts import sum_pfts
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

# LAI data file
#lai_phenology_file = "/Users/jb14389/Desktop/JULES/runs/roses/UK-Ham/1999-2020/namelists/AliceHolt_1999-2022_LAI.nc"
lai_phenology_file = '/Users/jb14389/Desktop/UK-Ham_JULES_emulator/data/lai/2026_10_22_UK-Ham_forest_LAI/lai/modis_latest/UK-Ham_LAI_daily_modis_dlog.nc'
LAI_source_file = '/Users/jb14389/Desktop/JULES/data/Alice_Holt/lai/Modis_Lai_data/MCD15A3H_Alice_Holt_LAI_1999_2020_Sami.csv'

plot_experimental_run = True

# allow input argument to turn off the experimental run
if(len(sys.argv) > 1):
    if(sys.argv[1] == "False"):
        plot_experimental_run = False
    elif(sys.argv[1] == "True"):
        plot_experimental_run = True
    else:
        print("Invalid argument. Please provide a boolean argument.")
        exit()

# Plot the flux data in groups of year_grouping years
year_grouping = [1,4]

smoothing = 30

# JULES output files
JULES_output_files = ["../outputs/Base_JULES/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/stom_opt_profit_max/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/stom_opt_sox/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/impairment_kmax/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/impairment_whole_trunk/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/experimental_run/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"]

# Drop the experimental run
if(not plot_experimental_run):
    JULES_output_files = JULES_output_files[:-1]

# Load the observation data
JULES_output_data = []

# Load the JULES output files
for file in JULES_output_files:
    current_array = open_dataset(file)
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)
    JULES_output_data.append(current_array)

# Load the LAI driving file
LAI_phenology_data = open_dataset(lai_phenology_file)

# Remove redundant dimensions
LAI_phenology_data = LAI_phenology_data.squeeze(dim=["x", "y"], drop=True)

# Reduce to sum LAI
LAI_phenology_data = sum_pfts(LAI_phenology_data, "lai_pft")

# Load the MODIS LAI data
LAI_data = pd.read_csv(LAI_source_file)

# Drop unnecessary columns and set the date as the index
LAI_data['date'] = pd.to_datetime(LAI_data['date'], format='%Y-%m-%dT%H:%M:%S')
LAI_data.set_index('date', inplace=True)
LAI_data = LAI_data['mean']
LAI_data = LAI_data.rename({'mean':'lai'})

# Drop the first row as it is garbage
LAI_data = LAI_data[1:]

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
observation_data = observation_data[["DateTime", "GPP", "LE" ]]

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['DateTime'])

# Convert to xarray
observation_data = observation_data.set_index('time')
observation_data = observation_data.to_xarray()

# Plot the flux data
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
                          additional_sub_plots = 1)

# Add LAI data to the plot
print("Adding LAI data to the plot...")
for i in range(0, len(JULES_output_data)):
    plot_daily_mean(JULES_output_data[i],
                    "LAI",
                    smoothing=smoothing,
                    axs = axs[3],
                    c=data_colours[i],
                    label=labels[i],
                    linestyle='-',
                    linewidth=1)

"""
# Add the LAI data to the plot
plot_daily_mean(LAI_phenology_data,
                "lai_pft_sum",
                smoothing=smoothing,
                axs = axs[3],
                c='black',
                label='Phenology LAI',
                linestyle=':',
                linewidth=1)
"""

axs[3].scatter(LAI_data.index, LAI_data.values, c='green', label='MODIS LAI')


# -- Format and save the plot --
# Get start and end of th plot
run_start_date = JULES_output_data[0].time.values[0].astype('datetime64[Y]')
run_end_date = JULES_output_data[0].time.values[-1].astype('datetime64[Y]') + np.timedelta64(1, 'Y')

# Set the x-axis range
axs[0].set_xlim(run_start_date, run_end_date - np.timedelta64(1, 'Y'))

# Set the y-axis range
axs[3].set_ylim(0, 8)

print(f"Saving plot to 'plots/LAI_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}.png'")
plt.savefig(f"plots/LAI_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}.png")

for year_grouping_size in year_grouping:

    # Check the output folder exists. If not create it.
    if(not os.path.exists(f'plots/{year_grouping_size}_year_plots/LAI/')):
        os.makedirs(f'plots/{year_grouping_size}_year_plots/LAI/')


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

            plt.savefig(f'plots/{year_grouping_size}_year_plots/LAI/UK-Ham_{start_date}_{end_date}_LAI.png')

plt.close()