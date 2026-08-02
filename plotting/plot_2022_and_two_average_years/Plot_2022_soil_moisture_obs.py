from xarray import open_dataset, concat
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import inspect
import pandas as pd

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Input variables --

top_layer_depth = 0.1  # m

# Keys
gpp_key = "GPP"
latent_heat_key = "Qle"
beta_key = "fsmc"
psi_root_key = "psi_root_zone_pft"
psi_leaf_key = "psi_leaf_pft"
PLC_key = "PLC_pft"
Soil_moisture_key = "SoilMoist"

# Plot settings

#Data from: https://cosmos.ceh.ac.uk/sites/ALIC1
cosmos_filename = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/Soil moisture content/COSMOS_UK_ALIC1_1D_202201010000_202312310000.csv"
alice_holt_filename = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/Soil moisture content/straits_soil_met_2017_2023_v20260710.csv"

smoothing_window = 4

lower_percentile = 0. #0.16
upper_percentile = 1. #0.84

# Plot formatting options
figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 18}
tick_text  = {'labelsize': 20}

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
                                   ["../../outputs/2022_and_two_average_years/Base_JULES/latest_run/",
                                    "../../outputs/2022_and_two_average_years/stom_opt_profit_max/latest_run/"
                                   ],
                                                               default_labels= ["Ctl", "Sperry"],
                                                               SOX_files=
                                   ["../../outputs/2022_and_two_average_years/stom_opt_sox/latest_run/"
                                   ],
                                                               SOX_labels= ["SOX"],
                                                               impairment_files=
                                   ["../../outputs/2022_and_two_average_years/impairment_kmax/latest_run/",
                                    "../../outputs/2022_and_two_average_years/impairment_whole_trunk/latest_run/"
                                   ],
                                                               impairment_labels= ["Kmax\nimpairment", "Whole trunk\nimpairment"],
                                                               impairment_colours = ["purple","orange"],
                                                               experimental_file=
                                   ["../../outputs/2022_and_two_average_years/experimental_run/latest_run/"
                                   ],
                                                               experimental_label= ["Experimental"])


# -- Load the JULES output files --
print("-- Load the JULES output files --")
JULES_output_data = []
JULES_output_file = []
JULES_output_year = []

for run_folder in JULES_output_files:
    # Grab all the JULES output files in the folder
    files = [f for f in os.listdir(run_folder) if f.endswith('.nc')]

    # Load the JULES output files
    data_list = []
    file_list = []
    year = []

    for file in files:
        if("dump" in file):
            continue
        current = open_dataset(run_folder + file)
        data_list.append(deepcopy(current))
        current.close()
        file_list.append(file)
        year.append(int(file.split("_")[-1].split(".")[0]))

    # Add to the JULES output data list
    JULES_output_data.append(deepcopy(data_list))
    JULES_output_file.append(deepcopy(file_list))
    JULES_output_year.append(deepcopy(year))

# -- Clean the data --
print("-- Clean the data --")
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):
        #print(f" Cleaning data for file {j+1}/{len(JULES_output_data[i])}: {JULES_output_file[i][j]}")


        # Reduce to the variables of interest
        JULES_output_data[i][j] = JULES_output_data[i][j][[Soil_moisture_key]]

        # Remove x and y coordinates
        JULES_output_data[i][j] = JULES_output_data[i][j].squeeze(['x','y'])

        # Remove latitude and longitude coordinates
        JULES_output_data[i][j] = JULES_output_data[i][j].drop_vars(["latitude", "longitude"])

# -- Convert to daily values --
print("-- Convert to daily values --")
# Run data
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):
        # Convert to daily mean
        JULES_output_data[i][j] = JULES_output_data[i][j].resample(time="1D").mean()

# -- Combine data --
print("-- Combine data --")
JULES_output_data_combined = []
for i in range(len(JULES_output_data)):
    # Setup variable to hold the combined data
    current_data_set = JULES_output_data[i][0]

    # Add and set value for the run year dimension
    current_data_set = current_data_set.assign_coords({'run_year':JULES_output_year[i][0]})

    for j in range(1, len(JULES_output_data[i])):
        tmp_data_set = JULES_output_data[i][j].assign_coords({'run_year':JULES_output_year[i][j]})

        current_data_set = concat([current_data_set, tmp_data_set], dim='run_year')

    JULES_output_data_combined.append(deepcopy(current_data_set))

# Soil layer heights
soil_height = np.array([0.05, 0.074, 0.11, 0.163, 0.242, 0.361])
density_of_water = 1000 # kg/m^3

# Convert soil moisture to volumetric water content in %
for i in range(len(JULES_output_data_combined)):
    for j in range(len(soil_height)):
        JULES_output_data_combined[i][Soil_moisture_key][:,:,j] = JULES_output_data_combined[i][Soil_moisture_key][:,:,j] / soil_height[j]
        JULES_output_data_combined[i][Soil_moisture_key][:, :, j] = JULES_output_data_combined[i][Soil_moisture_key][:, :, j] / density_of_water * 100

# Estimate the volumetric soil water content for the top 10cm of soil

# Get weighting of each layer
layer_weights = np.zeros(len(soil_height))
current_depth = 0
for i in range(len(soil_height)):
    # if layer starts before target depth
    if current_depth < top_layer_depth:
        # if layer ends before target depth
        if current_depth + soil_height[i] <= top_layer_depth:
            layer_weights[i] = soil_height[i]
        # if layer ends after target depth calcualte the proportion of the layer that is within the target depth
        else:
            layer_weights[i] = top_layer_depth - current_depth
    else:
        break
    current_depth += soil_height[i]

# Normalize the weights
layer_weights = layer_weights / top_layer_depth
print(f"Layer weights for top {top_layer_depth*100}cm: {layer_weights}")

for i in range(len(JULES_output_data_combined)):
    JULES_output_data_combined[i][Soil_moisture_key + "top 10cm"] = (['run_year', 'time'],
                                                                     np.zeros((JULES_output_data_combined[i][Soil_moisture_key].shape[0],
                                                                     JULES_output_data_combined[i][Soil_moisture_key].shape[1])))
    for j in range(len(soil_height)):
        JULES_output_data_combined[i][Soil_moisture_key + "top 10cm"] += JULES_output_data_combined[i][Soil_moisture_key][:,:,j] * layer_weights[j]

# -- Read and format COSMOS data --
cosmos = pd.read_csv(cosmos_filename, header=5, skiprows=[6, 7])
cosmos.rename(columns={cosmos.columns[0]: "timestamp"}, inplace=True)
cosmos["timestamp"] = pd.to_datetime(cosmos["timestamp"])

for col in cosmos.columns[1:]:
    cosmos[col] = pd.to_numeric(cosmos[col], errors="coerce")

# calculate 10 cm mean
cosmos["tdt10_mean"] = cosmos[["tdt1_vwc", "tdt2_vwc"]].mean(axis=1)

# -- Read and format Alice Holt data --
alice_holt = pd.read_csv(alice_holt_filename, header=0, parse_dates = ["TIMESTAMP"])

# calculate each height mean
alice_holt["SWC_005_mean"] = alice_holt[["SWC_005_1_Avg", "SWC_005_2_Avg"]].mean(axis=1) * 100
alice_holt["SWC_010_mean"] = alice_holt[["SWC_010_1_Avg", "SWC_010_2_Avg"]].mean(axis=1) * 100
alice_holt["SWC_020_mean"] = alice_holt[["SWC_020_1_Avg", "SWC_020_2_Avg"]].mean(axis=1) * 100
alice_holt["SWC_050_mean"] = alice_holt[["SWC_050_1_Avg", "SWC_050_2_Avg"]].mean(axis=1) * 100
alice_holt["SWC_100_mean"] = alice_holt[["SWC_100_1_Avg"]].mean(axis=1) * 100

# -- Plot the data --
plt.figure(figsize=(9, 6))

plt.plot(cosmos["timestamp"], cosmos["cosmos_vwc"], label="COSMOS", lw=2, c="orange")
#plt.plot(cosmos["timestamp"], cosmos["tdt10_mean"], label="Mean TDT (10 cm)", lw=2, c="green")
plt.plot(alice_holt["TIMESTAMP"], alice_holt["SWC_010_mean"], label="Alice Holt (10 cm)", lw=2, c="dimgrey")

for i in range(len(JULES_output_data_combined)):
    plt.plot(JULES_output_data_combined[i]["time"].values,
             JULES_output_data_combined[i][Soil_moisture_key + "top 10cm"].quantile(0.5, dim="run_year").values,
             label=labels[i], lw=2, color=data_colours[i], ls='-')
    plt.fill_between(JULES_output_data_combined[i]["time"].values,
                     JULES_output_data_combined[i][Soil_moisture_key + "top 10cm"].quantile(lower_percentile, dim="run_year").values,
                     JULES_output_data_combined[i][Soil_moisture_key + "top 10cm"].quantile(upper_percentile, dim="run_year").values,
                     color=data_colours[i], alpha=0.2)
plt.xlabel("Date", **axis_txt)
plt.ylabel("Volumetric Water Content (%)", **axis_txt)

plt.legend(**legend_txt)
plt.tight_layout()

plt.xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"))

plt.savefig("../plots/2022_and_two_normal_years/Soil_moisture_obs.png", dpi=300)
plt.close()

# -- Plot the Alice Holt data at each depth --

fig, axs = plt.subplots(5, 1, figsize=(9, 9), sharex=True, sharey=True)

# Plot the Alice Holt data at each depth
axs[0].plot(alice_holt["TIMESTAMP"], alice_holt["SWC_005_mean"], label="Alice Holt observation", lw=2, c = "dimgrey")
axs[1].plot(alice_holt["TIMESTAMP"], alice_holt["SWC_010_mean"], label="Alice Holt (10 cm)", lw=2, c = "dimgrey")
axs[2].plot(alice_holt["TIMESTAMP"], alice_holt["SWC_020_mean"], label="Alice Holt (20 cm)", lw=2, c = "dimgrey")
axs[3].plot(alice_holt["TIMESTAMP"], alice_holt["SWC_050_mean"], label="Alice Holt (50 cm)", lw=2, c = "dimgrey")
axs[4].plot(alice_holt["TIMESTAMP"], alice_holt["SWC_100_mean"], label="Alice Holt (100 cm)", lw=2, c = "dimgrey")

axs[1].plot(cosmos["timestamp"], cosmos["tdt10_mean"], label="COSMOS observation", lw=2, c="orange")

# Plot the JULES output data at each depth
# Identify soil layer each sample depth exists in
sim_depths = np.cumsum(soil_height)
print(f"Depths: {sim_depths}")
for i, depth in enumerate([0.05, 0.1, 0.2, 0.5, 1.0]):
    target_layer = 0

    while target_layer < len(sim_depths) and sim_depths[target_layer] < depth:
        target_layer += 1

    for j in range(len(JULES_output_data_combined)):
        axs[i].plot(JULES_output_data_combined[j]["time"].values,
                    JULES_output_data_combined[j][Soil_moisture_key][:,:,target_layer].quantile(0.5, dim="run_year").values,
                    label=labels[j], lw=2, color=data_colours[j], ls='-')
        axs[i].fill_between(JULES_output_data_combined[j]["time"].values,
                            JULES_output_data_combined[j][Soil_moisture_key][:,:,target_layer].quantile(lower_percentile, dim="run_year").values,
                            JULES_output_data_combined[j][Soil_moisture_key][:,:,target_layer].quantile(upper_percentile, dim="run_year").values,
                            color=data_colours[j], alpha=0.2)

plt.subplots_adjust(hspace=0., wspace=0.)
plt.xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"))

# construc the legend manually
legend_labels = [f"Alice Holt\nObservation", f"COSMOS\nobservation", f"{labels[0]}", f"{labels[1]}"]
legend_lines = [plt.Line2D([0], [0], color="grey", lw=2),
                plt.Line2D([0], [0], color="orange", lw=2),
                plt.Line2D([0], [0], color=data_colours[0], lw=2),
                plt.Line2D([0], [0], color=data_colours[1], lw=2)]

axs[0].legend(legend_lines, legend_labels, loc='upper left', ncol=len(legend_labels), fontsize=14, frameon=False)
# add text soil water content to y-axis as floting text
plt.text(0.02, 0.5, 'Volumetric Water Content (%)', va='center', rotation='vertical', transform=plt.gcf().transFigure, **axis_txt)

axs[0].set_ylabel("5cm",   **axis_txt)
axs[1].set_ylabel("10cm",  **axis_txt)
axs[2].set_ylabel("20cm",  **axis_txt)
axs[3].set_ylabel("50cm",  **axis_txt)
axs[4].set_ylabel("100cm", **axis_txt)

plt.savefig("../plots/2022_and_two_normal_years/Soil_moisture_obs_multi_layer.png", dpi=300)
plt.close()