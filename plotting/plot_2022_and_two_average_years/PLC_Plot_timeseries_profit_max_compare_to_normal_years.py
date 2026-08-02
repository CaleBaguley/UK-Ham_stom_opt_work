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

keys = []
dif_keys = []

for i in range(len(stress_indicator)):
    if stress_indicator[i] == 'beta':
        keys.append([gpp_key, latent_heat_key, beta_key])
        dif_keys.append([key + "_diff" for key in keys[-1]])
    elif stress_indicator[i] == 'wp':
        keys.append([gpp_key, latent_heat_key, psi_root_key, psi_leaf_key, PLC_key])
    else:
        raise ValueError(f"The input stress for indicator run set {i} must be either 'beta' or 'wp'.")

    dif_keys.append([key + "_diff" for key in keys[-1]])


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
JULES_output_files_sets = [['../../outputs/2022_and_two_average_years/stom_opt_profit_max/latest_run/',
                            '../../outputs/three_average_years/stom_opt_profit_max/latest_run/'
                           ],
                           ['../../outputs/2022_and_two_average_years/impairment_kmax/latest_run/',
                            '../../outputs/three_average_years/impairment_kmax/latest_run/'
                           ],
                           ['../../outputs/2022_and_two_average_years/impairment_whole_trunk/latest_run/',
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

output_file_names = ["PLC_Plot_timeseries_profit_max_compare_to_three_normal_years.png",
                     "PLC_Plot_timeseries_kmax_impairment_compare_to_three_normal_years.png",
                     "PLC_Plot_timeseries_whole_trunk_impairment_compare_to_three_normal_years.png"]

gpp_differences = []
LE_differences = []

# Loop over the different model runs e.g. profit max and kmax impairment
for k in range(len(JULES_output_files_sets)):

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
    for i, run_folder in enumerate(JULES_output_files_sets[k]):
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
            data_list.append(current)
            current.close()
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

            # Reduce to the variables of interest
            if stress_indicator[i] == 'beta':
                JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key, latent_heat_key, beta_key]]
            elif stress_indicator[i] == 'wp':
                JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key, latent_heat_key, psi_root_key, psi_leaf_key, PLC_key]]
            else:
                raise ValueError(f"The input stress for indicator run set {i} must be either 'beta' or 'wp'.")

            # Remove x and y coordinates
            JULES_output_data[i][j] = JULES_output_data[i][j].squeeze(['x','y'])

            # Remove latitude and longitude coordinates
            JULES_output_data[i][j] = JULES_output_data[i][j].drop_vars(["latitude", "longitude"])

            # Select pft 0
            JULES_output_data[i][j] = JULES_output_data[i][j].isel(pft=0)

    # ---------------------------------------------------------
    #  Convert to daily values
    # ---------------------------------------------------------
    print("-- Convert to daily values --")
    for i in range(len(JULES_output_data)):
        for j in range(len(JULES_output_data[i])):


            # Convert PLC to daily max
            # Make a separate version of this to override the mean calculation.
            tmp_plc_daily_max = JULES_output_data[i][j][PLC_key].resample(time="1D").max()

            # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
            # kgC -> gC: * 1000
            # s-1 -> timestep-1: * timestep
            timestep = JULES_output_data[i][j]["time"].values[1] - JULES_output_data[i][j]["time"].values[0]
            timestep = timestep.astype("timedelta64[s]").astype(int)
            JULES_output_data[i][j][gpp_key] = JULES_output_data[i][j][gpp_key] * 1000 * timestep

            # Convert to daily mean
            JULES_output_data[i][j] = JULES_output_data[i][j].resample(time="1D").mean()

            # Convert GPP to daily total
            steps_per_day = np.timedelta64(1, 'D').astype('timedelta64[s]').astype(int) / timestep
            JULES_output_data[i][j][gpp_key] = JULES_output_data[i][j][gpp_key] * steps_per_day

            # Set PLC to the daily maximum
            JULES_output_data[i][j][PLC_key] = tmp_plc_daily_max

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

    # Get the drought data file and year information
    drought_file_names = JULES_output_data_combined[0].file_name.values
    drought_first_years = [int(name.split("_")[-3]) for name in JULES_output_data_combined[0].file_name.values]
    drought_third_years = [int(name.split("_")[-1].split(".")[0]) for name in JULES_output_data_combined[0].file_name.values]

    # Loop over the non-2022 drought run sets
    for i, run_set in enumerate(JULES_output_data_combined[1:]):

        # Add a new key for the difference data
        run_set[dif_keys[k]] = run_set[keys[k]].copy(deep=True)

        # Identify the first and third years of the run set
        first_year = run_set.first_year.values
        third_year = run_set.third_year.values

        # Loop over all the different runs
        for j, runs_file in enumerate(run_set.file_name.values):

            # Identify the drought run with the same first and third years
            drought_index = 0
            for drought_index in range(len(drought_file_names)):
                if (drought_first_years[drought_index] == first_year[j]
                        and drought_third_years[drought_index] == third_year[j]):
                    print(f"Compare: {runs_file} with drought run {drought_file_names[drought_index]} for run set {i} with first year {first_year[j]} and third year {third_year[j]}.")

                    # Get the drought file name for the drought run with the same second year
                    drought_file_name = drought_file_names[drought_index]

                    # Add the difference data to the run set
                    for l in range(len(keys[k])):
                        run_set[dif_keys[k][l]].loc[dict(file_name=runs_file)] -= JULES_output_data_combined[0][keys[k][l]].sel(file_name=drought_file_name)
                        run_set[dif_keys[k][l]].loc[dict(file_name=runs_file)] *= -1  # Multiply by -1 to get the difference in the right direction
                        #run_set[dif_keys[k][l]].loc[dict(file_name=runs_file)] = np.abs(run_set[dif_keys[k][l]].loc[dict(file_name=runs_file)])

    # -------------------------------------------------------
    #  Smooth the data
    # -------------------------------------------------------
    print("-- Smooth the data --")
    for i in range(len(JULES_output_data_combined)):
        for key in JULES_output_data_combined[i].keys():
            JULES_output_data_combined[i][key] = (JULES_output_data_combined[i][key].rolling(time=smoothing_window,
                                                                                             center=True,
                                                                                             min_periods=1).mean())

    # -------------------------------------------------------
    #  Print run statistics
    # -------------------------------------------------------
    total_gpp = []
    total_LE = []
    for i in range(0,len(JULES_output_data_combined)):

        print(f"Detais for run set {JULES_output_files_sets[k][i]}:")

        # Get total GPP per year
        total_gpp.append(JULES_output_data_combined[i][gpp_key].groupby('time.year').sum(dim='time'))
        print(f"Total GPP for run set {JULES_output_files_sets[k][i]}:")
        for year in range(2021, 2024):
            print(f"{year}: {np.mean(total_gpp[i].sel(year=year)):.4g} +- {np.std(total_gpp[i].sel(year=year)):.4g} gC m-2")
            #print(total_gpp.sel(year=year))

        # Get total latent heat per year
        total_LE.append(JULES_output_data_combined[i][latent_heat_key].groupby('time.year').mean(dim='time'))
        print(f"Total latent heat for run set {JULES_output_files_sets[k][i]}:")
        for year in range(2021, 2024):
            print(f"{year}: {np.mean(total_LE[i].sel(year=year)):.4g} +- {np.std(total_LE[i].sel(year=year)):.4g} W m-2")
            #print(total_LE.sel(year=year))

        if(i > 0):
            print("Mean total GPP difference statistics:")
            for year in range(2021, 2024):
                print(f"{year}")

                total_gpp_diff = []
                total_LE_diff = []

                for l in range(len(total_gpp[i])):
                    for m in range(len(total_gpp[0])):
                        if(total_gpp[i].first_year.values[l] == total_gpp[0].first_year.values[m] and
                           total_gpp[i].third_year.values[l] == total_gpp[0].third_year.values[m]):
                            total_gpp_diff.append(total_gpp[i].sel(year=year).values[l] - total_gpp[0].sel(year=year).values[m])
                            total_LE_diff.append(total_LE[i].sel(year=year).values[l] - total_LE[0].sel(year=year).values[m])
                            break

                print(f"Mean total GPP difference: {np.mean(total_gpp_diff)/365:.2g} gC m-2 day-1")
                print(f"STD total GPP difference:  {np.std (total_gpp_diff)/365:.2g} gC m-2 day-1")

                #print(f"Mean: {365*np.mean(JULES_output_data_combined[i][gpp_key + '_diff'].sel(time=str(year)).values):.2g}")
                #print(f"STD : {365*np.std (JULES_output_data_combined[i][gpp_key + '_diff'].sel(time=str(year)).values):.2g}")

                print(f"Mean total LE difference: {np.mean(total_LE_diff):.2g} W m-2")
                print(f"STD total LE difference:  {np.std (total_LE_diff):.2g} W m-2")

                gpp_differences.append(deepcopy(total_gpp_diff))
                LE_differences.append(deepcopy(total_LE_diff))

                #print(f"Mean: {np.mean(JULES_output_data_combined[i].sel(time=str(year)).quantile(0.5, dim='file_name')[gpp_key + '_diff'].values):.2g}")
                #print(f"STD : {np.std (JULES_output_data_combined[i].sel(time=str(year)).quantile(0.5, dim='file_name')[gpp_key + '_diff'].values):.2g}")

            """# Plot histogram of total GPP differences
            min_value = min([min(gpp_differences[0]), min(gpp_differences[1]), min(gpp_differences[2])])
            max_value = max([max(gpp_differences[0]), max(gpp_differences[1]), max(gpp_differences[2])])

            bins = np.linspace(min_value, max_value, 21)

            plt.hist(gpp_differences[-3], bins=20, label = "2021")
            plt.hist(gpp_differences[-2], bins=20, label = "2022")
            plt.hist(gpp_differences[-1], bins=20, label = "2023")
            plt.legend()
            plt.title(f"Histogram of total GPP differences: {titles[k]}")
            plt.show()"""

            print("Mean Latent heat difference statistics:")
            for year in range(2021, 2024):
                print(f"{year}")
                print(f"Mean: {np.mean(JULES_output_data_combined[i][latent_heat_key + '_diff'].sel(time=str(year)).values):.2g}")
                print(f"STD : {np.std (JULES_output_data_combined[i][latent_heat_key + '_diff'].sel(time=str(year)).values):.2g}")

            print("Mean leaf water potential difference statistics:")
            for year in range(2021, 2024):
                print(f"{year}")
                print(f"Mean: {np.mean(JULES_output_data_combined[i][psi_leaf_key + '_diff'].sel(time=str(year)).values):.2g}")
                print(f"STD : {np.std (JULES_output_data_combined[i][psi_leaf_key + '_diff'].sel(time=str(year)).values):.2g}")

            print("Mean PLC difference statistics:")
            for year in range(2021, 2024):
                print(f"{year}")
                print(f"Mean: {np.mean(JULES_output_data_combined[i][PLC_key + '_diff'].sel(time=str(year)).values):.2g}")
                print(f"STD : {np.std (JULES_output_data_combined[i][PLC_key + '_diff'].sel(time=str(year)).values):.2g}")

    # -------------------------------------------------------
    #  Plot the data
    # -------------------------------------------------------

    print("-- Plot the data --")
    fig, axs = plt.subplots(8, figsize=fig_size, sharex=True, height_ratios = [2,1,2,1,2,1,2,1])

    for i in range(len(JULES_output_data_combined)):

        # Plot the GPP
        axs[0].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='file_name')[gpp_key].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder = 3)

        axs[0].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[gpp_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[gpp_key].values,
                            alpha=0.3,
                            color=data_colours[i],
                            zorder = 2)

        """axs[0].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='file_name')[gpp_key].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='file_name')[gpp_key].values,
                            alpha=0.1,
                            color=data_colours[i],
                            zorder = 1)"""

        # Plot the GPP difference
        if i > 0:
            axs[1].plot(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.5, dim='file_name')[gpp_key + "_diff"].values,
                        label=labels[i],
                        color='red',
                        zorder=3)

            axs[1].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[gpp_key + "_diff"].values,
                                JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[gpp_key + "_diff"].values,
                                alpha=0.3,
                                color=data_colours[0],
                                zorder=2)
    
            """axs[1].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(0.05, dim='file_name')[gpp_key + "_diff"].values,
                                JULES_output_data_combined[i].quantile(0.95, dim='file_name')[gpp_key + "_diff"].values,
                                alpha=0.1,
                                color=data_colours[0],
                                zorder=1)"""

        # Plot the latent heat
        axs[2].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='file_name')[latent_heat_key].values,
                    label=labels[i],
                    color=data_colours[i],
                    zorder = 3)
        axs[2].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[latent_heat_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[latent_heat_key].values,
                            alpha=0.3,
                            color=data_colours[i],
                            zorder = 2)
        """axs[2].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.05, dim='file_name')[latent_heat_key].values,
                            JULES_output_data_combined[i].quantile(0.95, dim='file_name')[latent_heat_key].values,
                            alpha=0.1,
                            color=data_colours[i],
                            zorder = 1)"""

        # Plot the latent heat difference
        if i > 0:
            axs[3].plot(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.5, dim='file_name')[latent_heat_key + "_diff"].values,
                        label=labels[i],
                        color='red',
                        zorder=3)

            axs[3].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[latent_heat_key + "_diff"].values,
                                JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[latent_heat_key + "_diff"].values,
                                alpha=0.3,
                                color=data_colours[0],
                                zorder=2)
    
            """axs[3].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(0.05, dim='file_name')[latent_heat_key  + "_diff"].values,
                                JULES_output_data_combined[i].quantile(0.95, dim='file_name')[latent_heat_key  + "_diff"].values,
                                alpha=0.1,
                                color=data_colours[0],
                                zorder=1)"""

        if stress_indicator[i] == 'wp':

            # Plot leaf water potential
            axs[4].plot(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.5, dim='file_name')[psi_leaf_key].values,
                        label=labels[i],
                        color=data_colours[i],
                        zorder = 3)
            axs[4].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[psi_leaf_key].values,
                                JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[psi_leaf_key].values,
                                alpha=0.3, color=data_colours[i],
                                zorder = 2)
            """axs[4].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(0.05, dim='file_name')[psi_leaf_key].values,
                                JULES_output_data_combined[i].quantile(0.95, dim='file_name')[psi_leaf_key].values,
                                alpha=0.1, color=data_colours[i],
                                zorder = 1)"""

            # Plot leaf water potential difference
            if i > 0:
                axs[5].plot(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.5, dim='file_name')[psi_leaf_key + "_diff"].values,
                            label=labels[i],
                            color='red',
                            zorder=3)

                axs[5].fill_between(JULES_output_data_combined[i].time.values,
                                    JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[psi_leaf_key + "_diff"].values,
                                    JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[psi_leaf_key + "_diff"].values,
                                    alpha=0.3, color=data_colours[0],
                                    zorder=2)
    
                """axs[5].fill_between(JULES_output_data_combined[i].time.values,
                                    JULES_output_data_combined[i].quantile(0.05, dim='file_name')[psi_leaf_key + "_diff"].values,
                                    JULES_output_data_combined[i].quantile(0.95, dim='file_name')[psi_leaf_key + "_diff"].values,
                                    alpha=0.1, color=data_colours[0],
                                    zorder=1)"""

            # Plot PLC
            axs[6].plot(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(0.5, dim='file_name')[PLC_key].values,
                        label=labels[i],
                        color=data_colours[i],
                        zorder = 3)
            axs[6].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[PLC_key].values,
                                JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[PLC_key].values,
                                alpha=0.3, color=data_colours[i],
                                zorder = 2)
            """axs[6].fill_between(JULES_output_data_combined[i].time.values,
                                JULES_output_data_combined[i].quantile(0.05, dim='file_name')[PLC_key].values,
                                JULES_output_data_combined[i].quantile(0.95, dim='file_name')[PLC_key].values,
                                alpha=0.1, color=data_colours[i],
                                zorder = 1)"""

            if i > 0:
                # Plot PLC difference
                axs[7].plot(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(0.5, dim='file_name')[PLC_key  + "_diff"].values,
                            label=labels[i],
                            color='red',
                            zorder=3)

                axs[7].fill_between(JULES_output_data_combined[i].time.values,
                                    JULES_output_data_combined[i].quantile(lower_percentile, dim='file_name')[PLC_key  + "_diff"].values,
                                    JULES_output_data_combined[i].quantile(upper_percentile, dim='file_name')[PLC_key + "_diff"].values,
                                    alpha=0.3, color=data_colours[0],
                                    zorder=2)
                                    
                """axs[7].fill_between(JULES_output_data_combined[i].time.values,
                                    JULES_output_data_combined[i].quantile(0.05, dim='file_name')[PLC_key + "_diff"].values,
                                    JULES_output_data_combined[i].quantile(0.95, dim='file_name')[PLC_key + "_diff"].values,
                                    alpha=0.1, color=data_colours[0],
                                    zorder=1)
"""

    # Add horizontal lines
    axs[1].axhline(0, color='black', lw=1, ls='--', zorder=0)
    axs[3].axhline(0, color='black', lw=1, ls='--', zorder=0)
    axs[5].axhline(0, color='black', lw=1, ls='--', zorder=0)
    axs[7].axhline(0, color='black', lw=1, ls='--', zorder=0)

    # Format the plot
    # Set x range
    axs[0].set_xlim([np.datetime64("2021-01-01"), np.datetime64("2024-01-01")])

    # Set y range
    axs[0].set_ylim([-1, 18])
    #axs[1].set_ylim([-6, 6])
    axs[2].set_ylim([-10, 100])
    #axs[3].set_ylim([-45, 45])
    axs[4].set_ylim([-1.5, 0.1])
    #axs[5].set_ylim([-0.5, 0.5])
    #axs[6].set_ylim([-1, 18])
    #axs[7].set_ylim([-10, 10])

    #axs[1].set_yscale('symlog')
    #axs[3].set_yscale('symlog')
    #axs[5].set_yscale('symlog')
    #axs[7].set_yscale('symlog')

    # Remove hspace
    plt.subplots_adjust(hspace=0.0)

    # Set labels
    axs[-1].set_xlabel("Time")

    axs[0].set_ylabel('GPP\n(gC $m^{-2}$ day$^{-1}$)')
    axs[1].set_ylabel('GPP difference\n(gC $m^{-2}$ day$^{-1}$)')
    axs[2].set_ylabel('Latent heat\n(W $m^{-2}$)')
    axs[3].set_ylabel('Latent heat\ndifference\n(W $m^{-2}$)')
    axs[4].set_ylabel('leaf water\npotential\n(MPa)')
    axs[5].set_ylabel("leaf water\npotential\ndifference\n(MPa)")
    axs[6].set_ylabel('maximum daily\nPLC (%)')
    axs[7].set_ylabel('maximum\ndaily\nPLC\ndifference\n(%)')

    # Set legend
    # Add a legend to the plots
    legend_labels = []
    legend_lines = []

    # Add the data lines to the legend
    for i in range(len(JULES_output_data_combined)):
        legend_labels.append(labels[i])
        legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

    axs[0].legend(legend_lines, legend_labels, ncol=3, loc="upper left")

    axs[0].set_title(titles[k], fontsize=16)

    # -- Save the plot --
    plt.savefig("../plots/2022_and_two_normal_years/" + output_file_names[k])
    plt.close()
