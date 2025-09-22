from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_max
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

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_2022.csv"

# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
  ["../../outputs/5_year_drought_outputs/stom_opt_profit_max/latest_run/UK-Ham_fluxnet2022_5year_profit_max.UK-Ham.nc"],
                                                               default_labels = ["profit_max"],
                                                               default_colours = ["red"],
                                                               SOX_files=[],
                                                               impairment_files=
  ["../../outputs/5_year_drought_outputs/impairment_kmax/latest_run/UK-Ham_fluxnet2022_5year_impairment_kmax.UK-Ham.nc",
  "../../outputs/5_year_drought_outputs/impairment_whole_trunk/latest_run/UK-Ham_fluxnet2022_5year_impairment_whole_trunk.UK-Ham.nc"],
                                                               experimental_file=
  [])

# Plot the flux data in groups of year_grouping years
year_grouping = [1,2,3,4]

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
stress_indicator = ["wp",
                    "wp",
                    "wp",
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
        # Select only the first pft
        print(JULES_output_data[i].coords)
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
                          psi_root_key = "psi_root_zone_pft",
                          psi_leaf_key = "psi_leaf_pft",
                          beta_key = "fsmc_gb",
                          observation_gpp_key = None,
                          observation_latent_heat_key = "LE",
                          observation_line_style = "-.",
                          observation_line_width = 3.,
                          additional_sub_plots = 1)

# -- Plot percentage loss of conductance --
print("Adding PLC data to the plot...")
for i in range(0, len(JULES_output_data)):
    if(stress_indicator[i] == "wp"):
        print(JULES_output_data[i][plc_key + "_mean"].values)
        plot_daily_max(JULES_output_data[i],
                        plc_key + "_mean",
                        smoothing=smoothing,
                        axs = axs[3],
                        c=data_colours[i],
                        label=labels[i])

# -- Format and save the plot --

# Set y-axis labels
axs[0].set_ylabel('GPP (gC $m^{-2}$ day$^{-1}$)')
axs[1].set_ylabel('Latent heat (W $m^{-2}$)')
axs[2].set_ylabel('Water potential (MPa)')
axs[3].set_ylabel('maximum daily PLC (%)')


# Get start and end of th plot
run_start_date = JULES_output_data[0].time.values[0].astype('datetime64[Y]')
run_end_date = JULES_output_data[0].time.values[-1].astype('datetime64[Y]') + np.timedelta64(1, 'Y')

# Move the water potential legend to the top
# Add legend to the water potential plot
WP_legend_labels = []
WP_legend_lines = []

WP_legend_labels.append("6am Root Zone Water Potential")
WP_legend_lines.append(plt.Line2D([0], [0], color="black", lw=2, linestyle=":"))
WP_legend_labels.append("Midday Leaf Water Potential")
WP_legend_lines.append(plt.Line2D([0], [0], color="black", lw=2))

axs[2].legend(WP_legend_lines, WP_legend_labels, ncol = 3, loc = "upper left")

# Set the x-axis range
axs[0].set_xlim(run_start_date, run_end_date - np.timedelta64(1, 'Y'))

print(f"Saving plot to '../plots/5_year_drought/PLC_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}_reduced_models.png'")
plt.savefig(f"../plots/5_year_drought/PLC_UK-Ham_Full_run_{run_start_date}_to_{run_end_date}_reduced_models.png")

for year_grouping_size in year_grouping:

    # Check the output folder exists. If not create it.
    if(not os.path.exists(f'../plots/5_year_drought/{year_grouping_size}_year_plots/PLC/')):
        os.makedirs(f'../plots/5_year_drought/{year_grouping_size}_year_plots/PLC/')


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

            plt.savefig(f'../plots/5_year_drought/{year_grouping_size}_year_plots/PLC/UK-Ham_{start_date}_{end_date}_PLC_reduced_models.png')

plt.close()