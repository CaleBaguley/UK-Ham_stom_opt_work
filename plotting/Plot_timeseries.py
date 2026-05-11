from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from input_handeling import run_input_handeling

# Observation data file
observation_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

smoothing = 4
year_grouping = [1,3,4]

# Handle input arguments
# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
                                   ["../outputs/Base_JULES/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                                    "../outputs/stom_opt_profit_max/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                                   ],
                                                               default_labels= ["Ctl", "Sperry"],
                                                               default_colours = ["blue", "red"],
                                                               SOX_files=
                                   ["../outputs/stom_opt_sox/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                                   ],
                                                               SOX_labels= ["SOX"],
                                                               impairment_files=
                                   ["../outputs/impairment_kmax/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                                    "../outputs/impairment_whole_trunk/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                                   ],
                                                               impairment_labels= ["Kmax\nimpairment", "Whole trunk\nimpairment"],
                                                               impairment_colours = ["purple","orange"],
                                                               experimental_file=
                                   ["../outputs/experimental_run/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                                   ],
                                                               experimental_label= ["Experimental"])

# Load the observation data
JULES_output_data = []

# Load the JULES output files
for file in JULES_output_files:
    print(f"Opening: {file}")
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
observation_data = observation_data[["DateTime", "GPP", "LE" ]]

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['DateTime'])

# Convert to xarray
observation_data = observation_data.set_index('time')
observation_data = observation_data.to_xarray()

# Get the first pft from the JULES output data
for i in range(len(JULES_output_data)):
    print(f"{JULES_output_files[i]}: {JULES_output_data[i].dims}")
    JULES_output_data[i] = JULES_output_data[i].sel(pft=0)
#    JULES_output_data[i] = JULES_output_data[i].sel(tile=0)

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
                          observation_line_width = 3.)

# Add canopy leaf water potential to the plot
if (False):
    for i in range(len(JULES_output_data)):
        if(i == len(JULES_output_data)-1):
            mid_day_data = JULES_output_data[i].where((JULES_output_data[i].time.dt.hour == 12) *
                                                      (JULES_output_data[i].time.dt.minute == 00),
                                                      drop=True)

            mid_day_data_som_transpiration_pft = mid_day_data.som_transpiration_pft.rolling(time=smoothing,
                                               center=True,
                                               min_periods=1).mean()

            mid_day_data_tveg_pft = mid_day_data.TVeg.rolling(time=smoothing,
                                                              center=True,
                                                              min_periods=1).mean()

            axs[1].plot(mid_day_data.time.values, mid_day_data_som_transpiration_pft.values * 2.501e6,
                        label=f"{labels[i]} stom opt transpiration",
                        color=data_colours[i],
                        linestyle=":")

            axs[1].plot(mid_day_data.time.values, mid_day_data_tveg_pft.values * 2.501e6,
                        label=f"{labels[i]} TVeg transpiration",
                        color="blue",
                        linestyle=":")

        if("psi_canopy_pft" in list(JULES_output_data[i].keys())):

            mid_day_data = JULES_output_data[i].where((JULES_output_data[i].time.dt.hour == 12) *
                                                      (JULES_output_data[i].time.dt.minute == 00),
                                                      drop=True)

            mid_day_data_som_psi_pft = mid_day_data.psi_canopy_pft

            # Remove any nan values
            mid_day_data_som_psi_pft = mid_day_data_som_psi_pft.dropna(dim="time", how="all")

            # Remove any infinite values
            mid_day_data_som_psi_pft = mid_day_data_som_psi_pft.where(np.isfinite(mid_day_data_som_psi_pft), drop=True)

            mid_day_data_som_psi_pft = mid_day_data_som_psi_pft.rolling(time=smoothing,
                                                                           center=True,
                                                                           min_periods=1).mean()

            axs[2].plot(mid_day_data_som_psi_pft.time.values, mid_day_data_som_psi_pft.values,
                        label=f"{labels[i]} canopy leaf water potential",
                        color='green',
                        linestyle=":")

            max_index = np.argmax(mid_day_data_som_psi_pft.values)
            min_index = np.argmin(mid_day_data_som_psi_pft.values)
            print("Max mid day leaf water potentials", mid_day_data_som_psi_pft.values[max_index])
            print("Max mid day leaf water potentials root zone water potential", mid_day_data.psi_root_zone_pft.values[max_index])
            print("Max mid day leaf water potentials time", mid_day_data_som_psi_pft.time.values[max_index])
            print("Max mid day leaf water potentials transpiration", mid_day_data_som_transpiration_pft.values[max_index])
            print("Max mid day leaf water potentials PLC", mid_day_data.PLC_canopy_pft.values[max_index])

            print("\n")
            print("Min mid day leaf water potentials", min(mid_day_data_som_psi_pft.values))
            print("Min mid day leaf water potentials root zone water potential", mid_day_data.psi_root_zone_pft.values[min_index])
            print("Min mid day leaf water potentials time", mid_day_data_som_psi_pft.time.values[min_index])
            print("Min mid day leaf water potentials transpiration", mid_day_data_som_transpiration_pft.values[min_index])
            print("Min mid day leaf water potentials PLC", mid_day_data.PLC_canopy_pft.values[min_index])

            '''# Set 3rd panel y-axis limits
            min_y = axs[2].get_ylim()[0]
            max_y = axs[2].get_ylim()[1]
    
            min_y = min(min_y, 1.1*mid_day_data_som_psi_pft.min().values)
            max_y = max(max_y, 1.1*mid_day_data_som_psi_pft.max().values)
    
            axs[2].set_ylim(min_y, max_y)'''

run_start_date = JULES_output_data[0].time.values[0].astype('datetime64[Y]')
run_end_date = JULES_output_data[0].time.values[-1].astype('datetime64[Y]') + np.timedelta64(1, 'Y')

# Set the x-axis range
axs[0].set_xlim(run_start_date, run_end_date - np.timedelta64(1, 'Y'))

plt.savefig(f"plots/UK-Ham_Full_run_{run_start_date}_to_{run_end_date}.png")

for year_grouping_size in year_grouping:

    # Check the output folder exists. If not create it.
    if(not os.path.exists(f'plots/{year_grouping_size}_year_plots/')):
        os.makedirs(f'plots/{year_grouping_size}_year_plots/')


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

            plt.savefig(f'plots/{year_grouping_size}_year_plots/UK-Ham_{start_date}_{end_date}.png')

plt.close()
"""
JULES_output_data[-1]["som_transpiration_pft"] #/= 18*10**(-2) # Convert from mol m-2 s-1 to kg m-2 s-1

transpiration_outputs = ["fqw", "ECanop", "TVeg", "som_transpiration_pft"]

fig, axs = plt.subplots(len(transpiration_outputs),
                        len(transpiration_outputs),
                        sharex=True,
                        sharey=True)

for i in range(len(transpiration_outputs)):
    for j in range(len(transpiration_outputs)):

        print(f"Plotting {transpiration_outputs[i]} vs {transpiration_outputs[j]}...")
        print(f"{transpiration_outputs[i]} shape: {JULES_output_data[-1][transpiration_outputs[i]].values.shape}")
        print(f"{transpiration_outputs[j]} shape: {JULES_output_data[-1][transpiration_outputs[j]].values.shape}")

        axs[i,j].axline((0, 0), slope=1)

        axs[i, j].scatter(JULES_output_data[-1][transpiration_outputs[j]].values,
                          JULES_output_data[-1][transpiration_outputs[i]].values,
                          alpha = 0.1,
                          edgecolor = "none")

        axs[i, j].set_aspect('equal', adjustable='box')

    axs[i, 0].set_ylabel(transpiration_outputs[i])
    axs[-1, i].set_xlabel(transpiration_outputs[i])

fig.subplots_adjust(wspace = 0, hspace=0)

plt.show()

plt.plot(JULES_output_data[-1].time.values, JULES_output_data[-1].psi_leaf_pft.values, label="beta", color="blue")
plt.plot(JULES_output_data[-1].time.values, JULES_output_data[-1].psi_canopy_pft.values, label="beta", color="red")
plt.plot(JULES_output_data[-1].time.values, JULES_output_data[-1].psi_root_zone_pft.values, label="beta", color="black")

min_y = min(JULES_output_data[-1].psi_leaf_pft.values)
max_y = max(JULES_output_data[-1].psi_leaf_pft.values)

print("min_y: ", min_y)
print("max_y: ", max_y)

plt.ylim(min_y, max_y)

plt.show()

plt.scatter(JULES_output_data[-1].psi_leaf_pft.values, JULES_output_data[-1].psi_canopy_pft.values, label="beta", color="blue")
plt.xlabel("Leaf water potential (MPa)")
plt.ylabel("Canopy water potential (MPa)")
plt.show()"""