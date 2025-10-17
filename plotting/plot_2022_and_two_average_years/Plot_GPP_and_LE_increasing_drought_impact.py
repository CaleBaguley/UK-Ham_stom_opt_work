from xarray import open_dataset, concat
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import inspect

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
Evaporation_key = "Evap"
Canopy_evaporation_key = "ECanop"
Vegitation_transpiration_key = "TVeg"
transpiration_key = "Transpiration"

# Labels
model_labels = ["profit max", "kmax impairment", "whole trunk impairment"]
model_labels_multi_line = ["profit\nmax", "kmax\nimpairment", "whole trunk\nimpairment"]
drought_run_labels = ["2022 drought", "Half 2022 rainfall drought", "Quarter 2022 rainfall drought"]

# Plot settings
smoothing_window = 4
fig_size = (10, 8)

lower_percentile = 0.16
upper_percentile = 0.84

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_drought_output_files_sets = [['../../outputs/2022_and_two_average_years/stom_opt_profit_max/latest_run/',
                                    '../../outputs/2022_and_two_average_years/half_rainfall/stom_opt_profit_max/latest_run/',
                                    '../../outputs/2022_and_two_average_years/quarter_rainfall/stom_opt_profit_max/latest_run/'
                                   ],
                                   ['../../outputs/2022_and_two_average_years/impairment_kmax/latest_run/',
                                    '../../outputs/2022_and_two_average_years/half_rainfall/impairment_kmax/latest_run/',
                                    '../../outputs/2022_and_two_average_years/quarter_rainfall/impairment_kmax/latest_run/'
                                   ],
                                   ['../../outputs/2022_and_two_average_years/impairment_whole_trunk/latest_run/',
                                    '../../outputs/2022_and_two_average_years/half_rainfall/impairment_whole_trunk/latest_run/',
                                    '../../outputs/2022_and_two_average_years/quarter_rainfall/impairment_whole_trunk/latest_run/',
                                   ]
                                  ]

JULES_average_year_output_files = ['../../outputs/three_average_years/stom_opt_profit_max/latest_run/',
                                   '../../outputs/three_average_years/impairment_kmax/latest_run/',
                                   '../../outputs/three_average_years/impairment_whole_trunk/latest_run/'
                                  ]


def get_years_from_filenames(file_list):
    years = []
    for current_file in file_list:
        years.append([int(current_file.split("_")[-3]),
                      int(current_file.split("_")[-2]),
                      int(current_file.split("_")[-1].split(".")[0])
                     ])
    return years


def get_yearly_GPP_and_LE_data(file_folder,
                              gpp_key,
                              transpiration_key,
                              Evaporation_key = "Evap",
                              Canopy_evaporation_key = "ECanop",
                              Vegitation_transpiration_key = "TVeg"
                              ):

    # Get the file addresses
    file_addresses = [f for f in os.listdir(file_folder) if f.endswith('.nc')]

    if (len(file_addresses) == 0):
        raise ValueError(
            f"No JULES output files found in {file_folder}. "
            f"Please check the folder path and ensure the files are present.")

    # Identify the three years used for each run from the file names
    run_years = get_years_from_filenames(file_addresses)

    # Get the yearly GPP and LE for each run
    yearly_GPP = []
    yearly_LE = []

    for current_file in file_addresses:
        current_data = open_dataset(os.path.join(file_folder, current_file))

        # -- Calculate the yearly GPP and LE --

        # Calcualte timestep in seconds
        timestep = current_data["time"].values[1] - current_data["time"].values[0]
        timestep = timestep.astype("timedelta64[s]").astype(int)

        # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
        # kgC -> gC: * 1000
        # s-1 -> timestep-1: * timestep
        current_data[gpp_key] = current_data[gpp_key] * 1000 * timestep

        # Combine transpiration sources
        current_data[transpiration_key] = (current_data[Evaporation_key]
                                           + current_data[Canopy_evaporation_key]
                                           + current_data[Vegitation_transpiration_key])

        # Convert transpiration from mm s-1 to mm timestep-1
        current_data[transpiration_key] = current_data[transpiration_key] * timestep

        # Get yearly GPP and LE
        # There is a partial year at the end of the dataset. [:-1] removes this partial year.
        yearly_GPP_current = current_data[gpp_key].groupby("time.year").sum(dim="time").values.flatten()[:-1]
        yearly_LE_current = current_data[transpiration_key].groupby("time.year").sum(dim="time").values.flatten()[:-1]

        # Store the yearly GPP and LE
        yearly_GPP.append(deepcopy(yearly_GPP_current))
        yearly_LE.append(deepcopy(yearly_LE_current))

        # Close the dataset
        current_data.close()

    return np.asarray(yearly_GPP), np.asarray(yearly_LE), np.asarray(run_years)

model_drought_differences_GPP = []
model_drought_differences_LE  = []

model_drought_percentage_differences_GPP = []
model_drought_percentage_differences_LE  = []

model_average_run_years = []

for model_index in range(len(JULES_drought_output_files_sets)):
    print(f"Processing model: {model_labels[model_index]}")

    # -- Process the non-drought runs --
    print(" Processing non-drought runs...")
    average_yearly_GPP, average_yearly_LE, average_run_years = get_yearly_GPP_and_LE_data(
        JULES_average_year_output_files[model_index],
        gpp_key,
        transpiration_key,
        Evaporation_key,
        Canopy_evaporation_key,
        Vegitation_transpiration_key
    )

    # -- Process the drought runs --
    print(" Processing drought runs...")
    drought_differences_GPP = []
    drought_differences_LE = []

    drought_percentage_differences_GPP = []
    drought_percentage_differences_LE = []

    for drought_run_index in range(len(drought_run_labels)):
        print(f"  Processing drought run: {drought_run_labels[drought_run_index]}")

        print("   Getting yearly GPP and LE data...")
        yearly_GPP, yearly_LE, run_years = get_yearly_GPP_and_LE_data(
            JULES_drought_output_files_sets[model_index][drought_run_index],
            gpp_key,
            transpiration_key,
            Evaporation_key,
            Canopy_evaporation_key,
            Vegitation_transpiration_key
        )

        print("   Calculating differences...")
        # Make coppy of the average year data to calculate the differences
        current_drought_run_difference_GPP = deepcopy(average_yearly_GPP)
        current_drought_run_difference_LE = deepcopy(average_yearly_LE)

        # Loop over all the average year runs and find the matching drought year to calculate the difference
        for average_year_run_index in range(average_yearly_GPP.shape[0]):
            # Find the index of the matching drought year run
            matching_drought_year_run_index = np.where(
                (run_years[:, 0] == average_run_years[average_year_run_index, 0])
                & (run_years[:, 2] == average_run_years[average_year_run_index, 2])
            )[0][0]

            current_drought_run_difference_GPP[average_year_run_index, :] = \
                (yearly_GPP[matching_drought_year_run_index, :]
                 - average_yearly_GPP[average_year_run_index, :])
            current_drought_run_difference_LE[average_year_run_index, :] = \
                (yearly_LE[matching_drought_year_run_index, :]
                 - average_yearly_LE[average_year_run_index, :])

        # Store the differences
        drought_differences_GPP.append(deepcopy(current_drought_run_difference_GPP))
        drought_differences_LE.append(deepcopy(current_drought_run_difference_LE))

        # Calculate the percentage differences
        current_drought_run_difference_GPP = (current_drought_run_difference_GPP / average_yearly_GPP) * 100
        current_drought_run_difference_LE = (current_drought_run_difference_LE / average_yearly_LE) * 100

        drought_percentage_differences_GPP.append(deepcopy(current_drought_run_difference_GPP))
        drought_percentage_differences_LE.append(deepcopy(current_drought_run_difference_LE))

    # -- Store the data --
    model_drought_differences_GPP.append(deepcopy(drought_differences_GPP))
    model_drought_differences_LE.append(deepcopy(drought_differences_LE))

    model_drought_percentage_differences_GPP.append(deepcopy(drought_percentage_differences_GPP))
    model_drought_percentage_differences_LE.append(deepcopy(drought_percentage_differences_LE))

    model_average_run_years.append(deepcopy(average_run_years))

model_drought_differences_GPP = np.asarray(model_drought_differences_GPP)
model_drought_differences_LE = np.asarray(model_drought_differences_LE)

model_drought_percentage_differences_GPP = np.asarray(model_drought_percentage_differences_GPP)
model_drought_percentage_differences_LE = np.asarray(model_drought_percentage_differences_LE)

# -- Plot the data --
print("Plotting the data...")

# Plot boxplots for each drought intensity
for drought_run_index in range(len(drought_run_labels)):
    print(f" Plotting drought run: {drought_run_labels[drought_run_index]}")

    print("  Plot differences...")
    # Create figure
    fig, axs = plt.subplots(2, 2, figsize=fig_size)

    # Plot GPP differences
    axs[0, 0].boxplot([model_drought_differences_GPP[0, drought_run_index, :, 1],
                       model_drought_differences_GPP[1, drought_run_index, :, 1],
                       model_drought_differences_GPP[2, drought_run_index, :, 1]
                      ],
                      widths=0.6)
    axs[0, 1].boxplot([model_drought_differences_GPP[0, drought_run_index, :, 2],
                       model_drought_differences_GPP[1, drought_run_index, :, 2],
                       model_drought_differences_GPP[2, drought_run_index, :, 2]
                      ],
                      widths=0.6)

    # Plot LE differences
    axs[1, 0].boxplot([model_drought_differences_LE[0, drought_run_index, :, 1],
                       model_drought_differences_LE[1, drought_run_index, :, 1],
                       model_drought_differences_LE[2, drought_run_index, :, 1]
                      ],
                      widths=0.6)
    axs[1, 1].boxplot([model_drought_differences_LE[0, drought_run_index, :, 2],
                       model_drought_differences_LE[1, drought_run_index, :, 2],
                       model_drought_differences_LE[2, drought_run_index, :, 2]
                      ],
                      widths=0.6)

    # Set titles and labels
    axs[0, 0].set_ylabel("GPP difference (gC m$^{-2}$)")
    axs[0, 1].set_ylabel("GPP difference (gC m$^{-2}$)")
    axs[1, 0].set_ylabel("Transpiration difference (mm m$^{-2}$)")
    axs[1, 1].set_ylabel("Transpiration difference (mm m$^{-2}$)")

    axs[0, 0].set_title(f"{drought_run_labels[drought_run_index]} drought impact")
    axs[0, 1].set_title("Post drought year impact")

    axs[1, 0].set_xticks([1, 2, 3], ["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])
    axs[1, 1].set_xticks([1, 2, 3], ["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])

    # Add horizontal lines at zero
    axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)

    # Remove vertical space between subplots
    plt.subplots_adjust(hspace=0., wspace=0.3)

    plt.savefig(f"../Plots/2022_and_two_normal_years/GPP_and_LE_{drought_run_labels[drought_run_index].replace(' ', '_')}_impact_boxplots.png",
                dpi=300,
                bbox_inches='tight')
    plt.close()

    print("  Plot percentage differences...")
    # Create figure
    fig, axs = plt.subplots(2, 2, figsize=fig_size)

    # Plot GPP differences
    axs[0, 0].boxplot([model_drought_percentage_differences_GPP[0, drought_run_index, :, 1],
                       model_drought_percentage_differences_GPP[1, drought_run_index, :, 1],
                       model_drought_percentage_differences_GPP[2, drought_run_index, :, 1]
                       ],
                      widths=0.6)
    axs[0, 1].boxplot([model_drought_percentage_differences_GPP[0, drought_run_index, :, 2],
                       model_drought_percentage_differences_GPP[1, drought_run_index, :, 2],
                       model_drought_percentage_differences_GPP[2, drought_run_index, :, 2]
                       ],
                      widths=0.6)

    # Plot LE differences
    axs[1, 0].boxplot([model_drought_percentage_differences_LE[0, drought_run_index, :, 1],
                       model_drought_percentage_differences_LE[1, drought_run_index, :, 1],
                       model_drought_percentage_differences_LE[2, drought_run_index, :, 1]
                       ],
                      widths=0.6)
    axs[1, 1].boxplot([model_drought_percentage_differences_LE[0, drought_run_index, :, 2],
                       model_drought_percentage_differences_LE[1, drought_run_index, :, 2],
                       model_drought_percentage_differences_LE[2, drought_run_index, :, 2]
                       ],
                      widths=0.6)

    # Set titles and labels
    axs[0, 0].set_ylabel("GPP difference (%)")
    axs[0, 1].set_ylabel("GPP difference (%)")
    axs[1, 0].set_ylabel("Transpiration difference (%)")
    axs[1, 1].set_ylabel("Transpiration difference (%)")

    axs[0, 0].set_title(f"{drought_run_labels[drought_run_index]} impact")
    axs[0, 1].set_title("Post drought year impact")

    axs[1, 0].set_xticks([1, 2, 3], ["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])
    axs[1, 1].set_xticks([1, 2, 3], ["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])

    # Add horizontal lines at zero
    axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)

    # Remove vertical space between subplots
    plt.subplots_adjust(hspace=0., wspace=0.3)

    plt.savefig(
        f"../Plots/2022_and_two_normal_years/GPP_and_LE_{drought_run_labels[drought_run_index].replace(' ', '_')}_percentage_impact_boxplots.png",
        dpi=300,
        bbox_inches='tight')
    plt.close()

# Plot impact of drought intensity
print(" Plotting impact of drought intensity...")

print("  Plot differences...")

# Create figure
fig, axs = plt.subplots(2, 2, figsize=fig_size)

# Plot each model
for model_index in range(len(model_labels)):
    # Change in GPP between drought intensities
    axs[0, 0].boxplot([model_drought_differences_GPP[model_index, 0, :, 1],
                       model_drought_differences_GPP[model_index, 1, :, 1],
                       model_drought_differences_GPP[model_index, 2, :, 1]
                       ],
                       positions= [model_index*4 + i for i in range(3)],
                       widths=0.6)
    axs[0, 1].boxplot([model_drought_differences_GPP[model_index, 0, :, 2],
                       model_drought_differences_GPP[model_index, 1, :,2],
                       model_drought_differences_GPP[model_index, 2, :, 2]
                      ],
                      positions=[model_index*4 + i for i in range(3)],
                      widths=0.6)

    # Change in GPP between drought intensities
    axs[1, 0].boxplot([model_drought_differences_LE[model_index, 0, :, 1],
                       model_drought_differences_LE[model_index, 1, :, 1],
                       model_drought_differences_LE[model_index, 2, :, 1]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)
    axs[1, 1].boxplot([model_drought_differences_LE[model_index, 0, :, 2],
                       model_drought_differences_LE[model_index, 1, :, 2],
                       model_drought_differences_LE[model_index, 2, :, 2]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)


# Set x-ticks
axs[1, 0].set_xticks([0,1,2, 4,5,6, 8,9,10],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')
axs[1, 1].set_xticks([0,1,2, 4,5,6, 8,9,10],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')

# Add model labels
axs_1_0_plt_range = axs[1, 0].get_ylim()[1] - axs[1, 0].get_ylim()[0]
axs_1_1_plt_range = axs[1, 1].get_ylim()[1] - axs[1, 1].get_ylim()[0]

for model_index in range(len(model_labels_multi_line)):
    axs[1, 0].text(model_index*4 + 1, axs[1, 0].get_ylim()[0] - axs_1_0_plt_range * 0.2,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)
    axs[1, 1].text(model_index*4 + 1, axs[1, 1].get_ylim()[0] - axs_1_1_plt_range * 0.2,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)

# Set titles and labels
axs[0, 0].set_ylabel("GPP difference (gC m$^{-2}$)")
axs[0, 1].set_ylabel("GPP difference (gC m$^{-2}$)")
axs[1, 0].set_ylabel("Transpiration difference (mm m$^{-2}$)")
axs[1, 1].set_ylabel("Transpiration difference (mm m$^{-2}$)")

axs[0, 0].set_title("Drought impact")
axs[0, 1].set_title("Post drought year impact")

# Add horizontal lines at zero
axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)

# Remove vertical space between subplots
plt.subplots_adjust(hspace=0., wspace=0.3)

plt.savefig(f"../Plots/2022_and_two_normal_years/GPP_and_LE_drought_intensity_impact_boxplots.png",
            dpi=300,
            bbox_inches='tight')
plt.close()

print("  Plot percentage differences...")

# Create figure
fig, axs = plt.subplots(2, 2, figsize=fig_size)

# Plot each model
for model_index in range(len(model_labels)):
    # Change in GPP between drought intensities
    axs[0, 0].boxplot([model_drought_percentage_differences_GPP[model_index, 0, :, 1],
                       model_drought_percentage_differences_GPP[model_index, 1, :, 1],
                       model_drought_percentage_differences_GPP[model_index, 2, :, 1]
                       ],
                       positions= [model_index*4 + i for i in range(3)],
                       widths=0.6)
    axs[0, 1].boxplot([model_drought_percentage_differences_GPP[model_index, 0, :, 2],
                       model_drought_percentage_differences_GPP[model_index, 1, :, 2],
                       model_drought_percentage_differences_GPP[model_index, 2, :, 2]
                      ],
                      positions=[model_index*4 + i for i in range(3)],
                      widths=0.6)

    # Change in GPP between drought intensities
    axs[1, 0].boxplot([model_drought_percentage_differences_LE[model_index, 0, :, 1],
                       model_drought_percentage_differences_LE[model_index, 1, :, 1],
                       model_drought_percentage_differences_LE[model_index, 2, :, 1]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)
    axs[1, 1].boxplot([model_drought_percentage_differences_LE[model_index, 0, :, 2],
                       model_drought_percentage_differences_LE[model_index, 1, :, 2],
                       model_drought_percentage_differences_LE[model_index, 2, :, 2]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)


# Set x-ticks
axs[1, 0].set_xticks([0,1,2, 4,5,6, 8,9,10],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')
axs[1, 1].set_xticks([0,1,2, 4,5,6, 8,9,10],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')

# Add model labels
axs_1_0_plt_range = axs[1, 0].get_ylim()[1] - axs[1, 0].get_ylim()[0]
axs_1_1_plt_range = axs[1, 1].get_ylim()[1] - axs[1, 1].get_ylim()[0]

for model_index in range(len(model_labels_multi_line)):
    axs[1, 0].text(model_index*4 + 1, axs[1, 0].get_ylim()[0] - axs_1_0_plt_range * 0.2,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)
    axs[1, 1].text(model_index*4 + 1, axs[1, 1].get_ylim()[0] - axs_1_1_plt_range * 0.2,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)

# Set titles and labels
axs[0, 0].set_ylabel("GPP difference (%)")
axs[0, 1].set_ylabel("GPP difference (%)")
axs[1, 0].set_ylabel("Transpiration difference (%)")
axs[1, 1].set_ylabel("Transpiration difference (%)")

axs[0, 0].set_title("Drought impact")
axs[0, 1].set_title("Post drought year impact")

# Add horizontal lines at zero
axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)

# Remove vertical space between subplots
plt.subplots_adjust(hspace=0., wspace=0.3)

plt.savefig(f"../Plots/2022_and_two_normal_years/GPP_and_LE_drought_intensity_percentage_impact_boxplots.png",
            dpi=300,
            bbox_inches='tight')
plt.close()

# -- Identify and print the outliers --
print("Identifying and printing outliers...")

for i, label in enumerate(["Drought year", "Post drought year"]):
    print(f"\n{label}")
    for drought_run_index in range(len(drought_run_labels)):
        print(f"\n Drought run: {drought_run_labels[drought_run_index]}")

        for model_index in range(len(model_labels)):
            print(f"\n  Model: {model_labels[model_index]}")

            # GPP differences
            current_data = model_drought_differences_GPP[model_index, drought_run_index, :, i+1].flatten()
            q1 = np.percentile(current_data, 25)
            q3 = np.percentile(current_data, 75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            lower_outlier = current_data < lower_bound
            upper_outlier = current_data > upper_bound
            outlier = lower_outlier | upper_outlier

            print(f"\n   GPP median: {np.median(current_data):.2f} gC m^-2")
            print(f"   GPP difference Q1 = {q1:.2f}, Q3 = {q3:.2f}, IQR = {iqr:.2f}")
            print(f"   GPP difference bounds: lower = {lower_bound:.2f}, upper = {upper_bound:.2f}")
            if outlier.any():
                print(f"   Drought year GPP difference outliers:")

                for run_id in range(len(outlier)):

                    if outlier[run_id]:
                        print(f"    Run years: {model_average_run_years[model_index][run_id]}, "
                              f"Outlier value: {current_data[run_id]:.2f} gC m^-2, "
                              f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")

            # GPP percentage differences
            current_data = model_drought_percentage_differences_GPP[model_index, drought_run_index, :, i+1].flatten()
            q1 = np.percentile(current_data, 25)
            q3 = np.percentile(current_data, 75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            lower_outlier = current_data < lower_bound
            upper_outlier = current_data > upper_bound
            outlier = lower_outlier | upper_outlier

            print(f"\n   GPP percentage median: {np.median(current_data):.2f} %")
            print(f"   GPP percentage difference Q1 = {q1:.2f}, Q3 = {q3:.2f}, IQR = {iqr:.2f}")
            print(f"   GPP percentage difference bounds: lower = {lower_bound:.2f}, upper = {upper_bound:.2f}")
            if outlier.any():
                print(f"   Drought year GPP percentage difference outliers:")

                for run_id in range(len(outlier)):

                    if outlier[run_id]:
                        print(f"    Run years: {model_average_run_years[model_index][run_id]}, "
                              f"Outlier value: {current_data[run_id]:.2f} %, "
                              f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")

            # LE differences
            current_data = model_drought_differences_LE[model_index, drought_run_index, :, i+1].flatten()
            q1 = np.percentile(current_data, 25)
            q3 = np.percentile(current_data, 75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            lower_outlier = current_data < lower_bound
            upper_outlier = current_data > upper_bound
            outlier = lower_outlier | upper_outlier

            print(f"\n   LE median: {np.median(current_data):.2f} mm m^-2")
            print(f"   LE difference Q1 = {q1:.2f}, Q3 = {q3:.2f}, IQR = {iqr:.2f}")
            print(f"   LE difference bounds: lower = {lower_bound:.2f}, upper = {upper_bound:.2f}")
            if outlier.any():
                print(f"   Drought year LE difference outliers:")

                for run_id in range(len(outlier)):

                    if outlier[run_id]:
                        print(f"    Run years: {model_average_run_years[model_index][run_id]}, "
                              f"Outlier value: {current_data[run_id]:.2f} mm m-2, "
                              f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")

            # LE percentage differences
            current_data = model_drought_percentage_differences_LE[model_index, drought_run_index, :, i+1].flatten()
            q1 = np.percentile(current_data, 25)
            q3 = np.percentile(current_data, 75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            lower_outlier = current_data < lower_bound
            upper_outlier = current_data > upper_bound
            outlier = lower_outlier | upper_outlier

            print(f"\n   LE percentage median: {np.median(current_data):.2f} %")
            print(f"   LE percentage difference Q1 = {q1:.2f}, Q3 = {q3:.2f}, IQR = {iqr:.2f}")
            print(f"   LE percentage difference bounds: lower = {lower_bound:.2f}, upper = {upper_bound:.2f}")
            if outlier.any():
                print(f"   Drought year LE percentage difference outliers:")

                for run_id in range(len(outlier)):

                    if outlier[run_id]:
                        print(f"    Run years: {model_average_run_years[model_index][run_id]}, "
                              f"Outlier value: {current_data[run_id]:.2f} %, "
                              f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")
