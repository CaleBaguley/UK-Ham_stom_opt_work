from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_mean, plot_daily_total, plot_daily_max
from xarray import open_dataset
from JULES_Plotting_and_Analysis.src.data_conversions.average_pfts import mean_pfts
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import inspect
import sys

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Input variables --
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
smoothing_window = 30
fig_size = (10, 8)
title = "Increasing drought length"

# Plot the flux data in groups of year_grouping years
year_grouping = [1,2,3,4]

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_2022.csv"

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
  ["../../outputs/increasing_drought_length_outputs/stom_opt_profit_max/latest_run/UK-Ham_fluxnet2022_5year_profit_max.UK-Ham.nc"],
                                                               default_labels = ["profit_max"],
                                                               default_colours = ["red"],
                                                                SOX_files=[],
                                                               impairment_files=
  ["../../outputs/increasing_drought_length_outputs/impairment_kmax/latest_run/UK-Ham_fluxnet2022_5year_impairment_kmax.UK-Ham.nc",
  "../../outputs/increasing_drought_length_outputs/impairment_whole_trunk/latest_run/UK-Ham_fluxnet2022_5year_impairment_whole_trunk.UK-Ham.nc"],
                                                               experimental_file=
  [])


# Load the JULES output files
JULES_output_data = []
for file in JULES_output_files:
    current_array = open_dataset(file)
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)
    current_array = current_array[["time", gpp_key, latent_heat_key, PLC_key]]
    JULES_output_data.append(current_array)

# Reduce to period
for i in range(len(JULES_output_data)):
    # Reduce to the period of interest
    JULES_output_data[i] = JULES_output_data[i].sel(time=slice("2022-01-01", "2026-01-01"))

plc_key = "PLC_pft"

# Stress indicators
stress_indicator = ["wp",
                    "wp",
                    "wp"]

# Load the observation data
observation_data = pd.read_csv(observation_file)

observation_data = observation_data.rename(columns={"time": "DateTime"})

# Reduce to key observation data
observation_data = observation_data[["DateTime", "LE" ]]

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
        JULES_output_data[i] = JULES_output_data[i].sel(pft=0)  # Select the first PFT for simplicity
        # Take the PLC of the first PFT
        JULES_output_data[i][plc_key + "_mean"] = JULES_output_data[i][plc_key]

# -- Convert to daily values --
# Convert GPP data units from kgC m-2 s-1 to gC m-2 timestep-1
# kgC -> gC: * 1000
# s-1 -> timestep-1: * timestep
for i in range(len(JULES_output_data)):
    timestep = JULES_output_data[i]["time"].values[1] - JULES_output_data[i]["time"].values[0]
    timestep = timestep.astype("timedelta64[s]").astype(int)
    JULES_output_data[i][gpp_key] = JULES_output_data[i][gpp_key] * 1000 * timestep

# Convert GPP data units from umol m-2 s-1 to gC m-2 timestep-1
# umol -> mol: * 1e-6
# molC -> gC: * 12.01
# s-1 -> timestep-1: * timestep
#timestep = observation_data["time"].values[1] - observation_data["time"].values[0]
#timestep = timestep.astype("timedelta64[s]").astype(int)
#observation_data[observation_gpp_key] = observation_data[observation_gpp_key] * 1e-6 * 12.01 * timestep

# -- Plot the flux data --
print("Plotting flux data...")

# --- Figure setup ---
# Create figure with multiple subplots.
fig, axs = plt.subplots(5, 1, figsize=fig_size, sharex=True, height_ratios = [2,1,2,1,2])

# Change padding around figure
plt.margins(0.05)

# Set the title of the plot
fig.suptitle(title, y = 0.93, fontsize = "xx-large", fontweight = "bold")

# Remove vertical spacing between subplots
plt.subplots_adjust(hspace=0.)

# Label the x-axis
axs[-1].set_xlabel('Date')

# Plot GPP data
print("Adding GPP data to the plot...")
for i in range(0, len(JULES_output_data)):
    plot_daily_total(JULES_output_data[i],
                    gpp_key,
                    smoothing=smoothing_window,
                    axs = axs[0],
                    c=data_colours[i],
                    label=labels[i])

# Plot differences in GPP data
print("Adding GPP difference data to the plot...")
sperry_daily_total_GPP = JULES_output_data[0]['GPP'].resample(time="1D").sum()
for i in range(1, len(JULES_output_data)):
    current_daily_total_GPP = JULES_output_data[i]['GPP'].resample(time="1D").sum()
    GPP_difference = current_daily_total_GPP - sperry_daily_total_GPP

    # Smooth difference
    GPP_difference = GPP_difference.rolling(time=smoothing_window,
                                            center=True,
                                            min_periods=1).mean()

    axs[1].plot(current_daily_total_GPP.time,
                GPP_difference,
                color=data_colours[i],
                label=labels[i],
                linestyle='-',
                linewidth=1.5)

# Plot latent heat data
print("Adding latent heat data to the plot...")
for i in range(0, len(JULES_output_data)):
    plot_daily_mean(JULES_output_data[i],
                    latent_heat_key,
                    smoothing=smoothing_window,
                    axs = axs[2],
                    c=data_colours[i],
                    label=labels[i])

# Plot differences in latent heat data
print("Adding latent heat difference data to the plot...")
sperry_daily_average_LE = JULES_output_data[0][latent_heat_key].resample(time="1D").mean()
for i in range(1, len(JULES_output_data)):
    current_daily_average_LE = JULES_output_data[i][latent_heat_key].resample(time="1D").mean()
    LE_difference = current_daily_average_LE - sperry_daily_average_LE

    # Smooth difference
    LE_difference = LE_difference.rolling(time=smoothing_window,
                                            center=True,
                                            min_periods=1).mean()

    axs[3].plot(current_daily_average_LE.time,
                LE_difference,
                color=data_colours[i],
                label=labels[i],
                linestyle='-',
                linewidth=1.5)


# -- Plot percentage loss of conductance --
print("Adding PLC data to the plot...")
for i in range(0, len(JULES_output_data)):
    if(stress_indicator[i] == "wp"):
        plot_daily_max(JULES_output_data[i],
                        plc_key + "_mean",
                        smoothing=smoothing_window,
                        axs = axs[4],
                        c=data_colours[i],
                        label=labels[i])

# -- Add drought period shading --
for current_axs_index in range(len(axs)):
    for i in range(0, 5):
        axs[current_axs_index].axvspan(pd.Timestamp("2022-07-03") + pd.DateOffset(years=i) - pd.DateOffset(days=35*i),
                                       pd.Timestamp("2022-08-16") + pd.DateOffset(years=i),
                                       color='grey',
                                       zorder=0)

# -- Format and save the plot --

# Set the y-axis labels
axs[0].set_ylabel('GPP\n(gC $m^{-2}$ day$^{-1}$)')
axs[1].set_ylabel('GPP difference\n(gC $m^{-2}$ day$^{-1}$)')
axs[2].set_ylabel('Latent heat\n(W $m^{-2}$)')
axs[3].set_ylabel('Latent heat\ndifference\n(W $m^{-2}$)')
axs[4].set_ylabel('maximum daily\nPLC (%)')

# Add horizontal zero line to the difference plots
axs[1].axhline(0, color='black', lw=0.5, ls='--')
axs[3].axhline(0, color='black', lw=0.5, ls='--')

# Get start and end of th plot
run_start_date = JULES_output_data[0].time.values[0].astype('datetime64[Y]')
run_end_date = JULES_output_data[0].time.values[-1].astype('datetime64[Y]') + np.timedelta64(1, 'Y')


# Set the x-axis range
axs[0].set_xlim(run_start_date, run_end_date - np.timedelta64(1, 'Y'))

print(f"Saving plot to '../plots/increasing_drought_length/PLC_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}_reduced_models_difference.png'")
plt.savefig(f"../plots/increasing_drought_length/PLC_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}_reduced_models_difference.png")

for year_grouping_size in year_grouping:

    # Check the output folder exists. If not create it.
    if(not os.path.exists(f'../plots/increasing_drought_length/{year_grouping_size}_year_plots/PLC/')):
        os.makedirs(f'../plots/increasing_drought_length/{year_grouping_size}_year_plots/PLC/')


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

            plt.savefig(f'../plots/increasing_drought_length/{year_grouping_size}_year_plots/PLC/UK-Ham_{start_date}_{end_date}_PLC_reduced_models_difference.png')

plt.close()