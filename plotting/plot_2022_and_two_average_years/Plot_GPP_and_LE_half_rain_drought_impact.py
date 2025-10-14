from matplotlib.lines import lineStyles
from xarray import open_dataset, concat
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import inspect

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
Evaporation_key = "Evap"
Canopy_evaporation_key = "ECanop"
Vegitation_transpiration_key = "TVeg"
transpiration_key = "Transpiration"

# Labels
labels = ["profit max", "kmax impairment", "whole trunk impairment"]

# Plot settings
smoothing_window = 4
fig_size = (10, 8)

lower_percentile = 0.16
upper_percentile = 0.84

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files_sets = [['../../outputs/2022_and_two_average_years/half_rainfall/stom_opt_profit_max/latest_run/',
                            '../../outputs/three_average_years/stom_opt_profit_max/latest_run/'
                           ],
                           ['../../outputs/2022_and_two_average_years/half_rainfall/impairment_kmax/latest_run/',
                            '../../outputs/three_average_years/impairment_kmax/latest_run/'
                           ],
                           ['../../outputs/2022_and_two_average_years/half_rainfall/impairment_whole_trunk/latest_run/',
                            '../../outputs/three_average_years/impairment_whole_trunk/latest_run/'
                           ]
                          ]

titles = ['Profit max post 2022',
          'kmax impairment',
          'Whole trunk impairment']

labels = ['2022 drought run',
          'Control run']

data_colours = ['red',
                'blue']

output_file_names = ["PLC_Plot_timeseries_profit_max_compare_to_three_normal_years_half_rainfall.png",
                     "PLC_Plot_timeseries_kmax_impairment_compare_to_three_normal_years_half_rainfall.png",
                     "PLC_Plot_timeseries_whole_trunk_impairment_compare_to_three_normal_years_half_rainfall.png"]

year_1_gpp_differences = []
year_2_gpp_differences = []
year_3_gpp_differences = []

year_1_gpp_percentage_differences = []
year_2_gpp_percentage_differences = []
year_3_gpp_percentage_differences = []

year_1_transpiration_differences = []
year_2_transpiration_differences = []
year_3_transpiartion_differences = []

year_1_transpiration_percentage_differences = []
year_2_transpiration_percentage_differences = []
year_3_transpiration_percentage_differences = []

# Loop over the different model runs e.g. profit max and kmax impairment
for model_id in range(len(JULES_output_files_sets)):

    # -------------------------------------------------------------------
    #  Load the JULES output files
    # -------------------------------------------------------------------
    print("-- Load the JULES output files --")
    JULES_output_data = []
    JULES_output_file = []
    JULES_output_first_year  = []
    JULES_output_second_year = []
    JULES_output_third_year  = []

    # Loop over each of the folders containing the JULES output files
    # e.g. folders containing the 2022 plus two normal years runs and
    # the three normal years runs
    for i, run_folder in enumerate(JULES_output_files_sets[model_id]):
        # Grab all the JULES output files in the folder
        files = [f for f in os.listdir(run_folder) if f.endswith('.nc')]

        if(len(files) == 0):
            raise ValueError(f"No JULES output files found in {run_folder}. Please check the folder path and ensure the files are present.")

        # Load the JULES output files
        data_list = []
        file_list = []
        first_year = []
        second_year = []
        third_year = []
        id = []

        for file in files:
            current = open_dataset(run_folder + file)
            data_list.append(deepcopy(open_dataset(run_folder + file)))
            file_list.append(file)

            first_year.append(int(file.split("_")[-3]))
            second_year.append(int(file.split("_")[-2]))
            third_year.append(int(file.split("_")[-1].split(".")[0]))

        # Add to the JULES output data list
        JULES_output_data.append(deepcopy(data_list))
        JULES_output_file.append(deepcopy(file_list))
        JULES_output_first_year.append(deepcopy(first_year))
        JULES_output_second_year.append(deepcopy(second_year))
        JULES_output_third_year.append(deepcopy(third_year))

    # -- Clean the data --
    print("-- Clean the data --")
    for i in range(len(JULES_output_data)):
        for j in range(len(JULES_output_data[i])):

            # Select only the variables of interest
            JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key,
                                                               latent_heat_key,
                                                               Evaporation_key,
                                                               Canopy_evaporation_key,
                                                               Vegitation_transpiration_key
                                                               ]]

            # Remove x and y coordinates
            JULES_output_data[i][j] = JULES_output_data[i][j].squeeze(['x','y'])

            # Remove latitude and longitude coordinates
            JULES_output_data[i][j] = JULES_output_data[i][j].drop_vars(["latitude", "longitude"])

            # Select pft 0
            #JULES_output_data[i][j] = JULES_output_data[i][j].isel(pft=0)

            # Get total transpiration
            JULES_output_data[i][j][transpiration_key] = (JULES_output_data[i][j][Vegitation_transpiration_key]
                                                          + JULES_output_data[i][j][Canopy_evaporation_key]
                                                          + JULES_output_data[i][j][Evaporation_key])

            # Reduce vriables to only those needed
            JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key,
                                                               transpiration_key
                                                               ]]

    # ---------------------------------------------------------
    #  Convert to yearly total
    # ---------------------------------------------------------
    print("-- Convert to yearly totals --")
    for i in range(len(JULES_output_data)):
        for j in range(len(JULES_output_data[i])):

            # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
            # kgC -> gC: * 1000
            # s-1 -> timestep-1: * timestep
            timestep = JULES_output_data[i][j]["time"].values[1] - JULES_output_data[i][j]["time"].values[0]
            timestep = timestep.astype("timedelta64[s]").astype(int)
            JULES_output_data[i][j][gpp_key] = JULES_output_data[i][j][gpp_key] * 1000 * timestep

            # Convert transpiration from mm s-1 to mm timestep-1
            JULES_output_data[i][j][transpiration_key] = JULES_output_data[i][j][transpiration_key] * timestep

            # Convert to yearly total
            JULES_output_data[i][j] = JULES_output_data[i][j].groupby('time.year').sum(dim='time')

            #print(f"Mean annual GPP for run set {JULES_output_files_sets[model_id][i]}, file {JULES_output_file[i][j]}:")
            #print(f"{JULES_output_data[i][j][gpp_key].values} gC m-2")

    # -------------------------------------------------------
    #  Combine the data
    # -------------------------------------------------------
    print("-- Combine data --")
    JULES_output_data_combined = []
    # Loop over the different model runs

    for i in range(len(JULES_output_data)):
        # Setup variable to hold the combined data
        current_data_set = JULES_output_data[i][0]

        # Add and set value for the first and second years
        current_data_set = current_data_set.assign_coords({'first_year':JULES_output_first_year[i][0],
                                                           'second_year':JULES_output_second_year[i][0],
                                                           'third_year':JULES_output_third_year[i][0]})

        # Add and set the file name as a dimension
        current_data_set = current_data_set.assign_coords({'file_name': JULES_output_file[i][0]})

        # Loop through the rest of the files for the current model and concatenate them
        for j in range(1, len(JULES_output_data[i])):

            # Add the first and second years as coordinates
            tmp_data_set = JULES_output_data[i][j].assign_coords({'first_year' :JULES_output_first_year[i][j],
                                                                  'second_year':JULES_output_second_year[i][j],
                                                                  'third_year' :JULES_output_third_year[i][j]})

            # Add the file name as a dimension
            tmp_data_set = tmp_data_set.assign_coords({'file_name':JULES_output_file[i][j]})

            # Concatenate the data sets along the file_name dimension
            current_data_set = concat([current_data_set, tmp_data_set], dim='file_name')

        JULES_output_data_combined.append(deepcopy(current_data_set))

    # -------------------------------------------------------
    #  Create difference data
    # -------------------------------------------------------
    print("-- Create difference data --")

    current_year1_gpp_differences = []
    current_year2_gpp_differences = []
    current_year3_gpp_differences = []

    current_year1_gpp_percentage_differences = []
    current_year2_gpp_percentage_differences = []
    current_year3_gpp_percentage_differences = []

    current_year1_transpiration_differences = []
    current_year2_transpiration_differences = []
    current_year3_transpiration_differences = []

    current_year1_transpiration_percentage_differences = []
    current_year2_transpiration_percentage_differences = []
    current_year3_transpiration_percentage_differences = []

    # Loop over the different normal runs and calculate the difference

    for i, current_data_set in enumerate(JULES_output_data_combined[1:]):

        # loop through each of the files
        for j in range(current_data_set.sizes['file_name']):

            # Get the first and last year of the current file for matching
            first_year = current_data_set.isel(file_name=j).first_year.values
            third_year = current_data_set.isel(file_name=j).third_year.values

            # Find the file in the 2022 data set with the same first and last year
            # The middel year will always be 2022 for the drought runs
            for current_drought_file_index in range(JULES_output_data_combined[0].sizes['file_name']):

                drought_first_year = JULES_output_data_combined[0].isel(file_name=current_drought_file_index).first_year.values
                drought_third_year = JULES_output_data_combined[0].isel(file_name=current_drought_file_index).third_year.values

                # Check if the first and third years match
                if (first_year == drought_first_year) and (third_year == drought_third_year):

                    # Calculate the GPP and LE differences for each of the three years
                    gpp_diff = JULES_output_data_combined[0].isel(file_name=current_drought_file_index)[gpp_key] - current_data_set.isel(file_name=j)[gpp_key]
                    Transpiration_diff = JULES_output_data_combined[0].isel(file_name=current_drought_file_index)[transpiration_key] - current_data_set.isel(file_name=j)[transpiration_key]

                    current_year1_gpp_differences.append(deepcopy(gpp_diff.values[0]))
                    current_year2_gpp_differences.append(deepcopy(gpp_diff.values[1]))
                    current_year3_gpp_differences.append(deepcopy(gpp_diff.values[2]))

                    current_year1_gpp_percentage_differences.append(deepcopy((gpp_diff.values[0] / current_data_set.isel(file_name=j)[gpp_key].values[0]) * 100))
                    current_year2_gpp_percentage_differences.append(deepcopy((gpp_diff.values[1] / current_data_set.isel(file_name=j)[gpp_key].values[1]) * 100))
                    current_year3_gpp_percentage_differences.append(deepcopy((gpp_diff.values[2] / current_data_set.isel(file_name=j)[gpp_key].values[2]) * 100))

                    current_year1_transpiration_differences.append(deepcopy(Transpiration_diff.values[0]))
                    current_year2_transpiration_differences.append(deepcopy(Transpiration_diff.values[1]))
                    current_year3_transpiration_differences.append(deepcopy(Transpiration_diff.values[2]))

                    current_year1_transpiration_percentage_differences.append(deepcopy((Transpiration_diff.values[0] / current_data_set.isel(file_name=j)[transpiration_key].values[0]) * 100))
                    current_year2_transpiration_percentage_differences.append(deepcopy((Transpiration_diff.values[1] / current_data_set.isel(file_name=j)[transpiration_key].values[1]) * 100))
                    current_year3_transpiration_percentage_differences.append(deepcopy((Transpiration_diff.values[2] / current_data_set.isel(file_name=j)[transpiration_key].values[2]) * 100))

                    break

    year_1_gpp_differences.append(deepcopy(current_year1_gpp_differences))
    year_2_gpp_differences.append(deepcopy(current_year2_gpp_differences))
    year_3_gpp_differences.append(deepcopy(current_year3_gpp_differences))

    year_1_gpp_percentage_differences.append(deepcopy(current_year1_gpp_percentage_differences))
    year_2_gpp_percentage_differences.append(deepcopy(current_year2_gpp_percentage_differences))
    year_3_gpp_percentage_differences.append(deepcopy(current_year3_gpp_percentage_differences))

    year_1_transpiration_differences.append(deepcopy(current_year1_transpiration_differences))
    year_2_transpiration_differences.append(deepcopy(current_year2_transpiration_differences))
    year_3_transpiartion_differences.append(deepcopy(current_year3_transpiration_differences))

    year_1_transpiration_percentage_differences.append(deepcopy(current_year1_transpiration_percentage_differences))
    year_2_transpiration_percentage_differences.append(deepcopy(current_year2_transpiration_percentage_differences))
    year_3_transpiration_percentage_differences.append(deepcopy(current_year3_transpiration_percentage_differences))

# Plot figure comparing the GPP and transpiration differences due to the drought between the different model runs

fig, axs = plt.subplots(2, 2, figsize=fig_size, sharex=True)


axs[0,0].boxplot(year_2_gpp_differences, widths=0.6)
axs[0,1].boxplot(year_3_gpp_differences, widths=0.6)
axs[0,0].set_ylabel("GPP difference (gC m$^{-2}$)")
axs[0,1].set_ylabel("GPP difference (gC m$^{-2}$)")

axs[1,0].boxplot(year_2_transpiration_differences, widths=0.6)#, labels=["profit max", "kmax impairment", "whole trunk impairment"])
axs[1,1].boxplot(year_3_transpiartion_differences, widths=0.6)#, labels=["profit max", "kmax impairment", "whole trunk impairment"])
axs[1,0].set_ylabel("Transpiration difference (mm m$^{-2}$)")
axs[1,1].set_ylabel("Transpiration difference (mm m$^{-2}$)")

axs[0,0].axhline(0, color='black', linestyle = '--', linewidth=0.8)
axs[0,1].axhline(0, color='black', linestyle = '--', linewidth=0.8)
axs[1,0].axhline(0, color='black', linestyle = '--', linewidth=0.8)
axs[1,1].axhline(0, color='black', linestyle = '--', linewidth=0.8)

plt.subplots_adjust(hspace=0., wspace=0.3)

axs[0,0].set_title("2022 drought impact")
axs[0,1].set_title("Post drought year impact")

axs[1,0].set_xticks([1,2,3],["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])
axs[1,1].set_xticks([1,2,3],["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])

plt.savefig("../Plots/2022_and_two_normal_years/GPP_and_LE_half_rainfal_drought_impact_boxplots.png", dpi=300, bbox_inches='tight')
plt.close()

# Plot figure comparing the GPP and transpiration percentage differences due to the drought between the different model runs

fig, axs = plt.subplots(2, 2, figsize=fig_size, sharex=True)


axs[0,0].boxplot(year_2_gpp_percentage_differences, widths=0.6)
axs[0,1].boxplot(year_3_gpp_percentage_differences, widths=0.6)
axs[0,0].set_ylabel("GPP difference (%)")
axs[0,1].set_ylabel("GPP difference (%)")

axs[1,0].boxplot(year_2_transpiration_percentage_differences, widths=0.6)#, labels=["profit max", "kmax impairment", "whole trunk impairment"])
axs[1,1].boxplot(year_3_transpiration_percentage_differences, widths=0.6)#, labels=["profit max", "kmax impairment", "whole trunk impairment"])
axs[1,0].set_ylabel("Transpiration difference (%)")
axs[1,1].set_ylabel("Transpiration difference (%)")

axs[0,0].axhline(0, color='black', linestyle = '--', linewidth=0.8)
axs[0,1].axhline(0, color='black', linestyle = '--', linewidth=0.8)
axs[1,0].axhline(0, color='black', linestyle = '--', linewidth=0.8)
axs[1,1].axhline(0, color='black', linestyle = '--', linewidth=0.8)

plt.subplots_adjust(hspace=0., wspace=0.3)

axs[0,0].set_title("2022 drought impact")
axs[0,1].set_title("Post drought year impact")

axs[1,0].set_xticks([1,2,3],["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])
axs[1,1].set_xticks([1,2,3],["profit max", "kmax\nimpairment", "whole trunk\nimpairment"])

plt.savefig("../Plots/2022_and_two_normal_years/GPP_and_LE_half_rainfal_drought_percentage_impact_boxplots.png", dpi=300, bbox_inches='tight')
plt.close()
