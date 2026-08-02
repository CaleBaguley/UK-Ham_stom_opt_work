import pandas as pd
from xarray import open_dataset, concat
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import inspect

# -- Input variables --

print_outliers = False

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
model_labels = ["CTRL", "Profit-max", "$k_{max}$-impaired", "Trunk-impaired"]
model_labels_multi_line = ["CTRL", "Profit-\nmax", "$k_{max}$-\nimpaired", "Trunk-\nimpaired"]
drought_run_labels = ["2022 drought", "Half 2022 rainfall drought", "Quarter 2022 rainfall drought"]

# Plot settings
fig_size = (18, 8)
fig_size_intensity_plots = (18, 8)

# -- Source files --
# Handle input arguments
# Set up the file address for the 2022 2023 run files
JULES_2022_2023_output_files_sets = [['../../outputs/average_year_2022_2023/Base_JULES/latest_run/',
                                    '../../outputs/average_year_2022_2023/half_rainfall/Base_JULES/latest_run/',
                                    '../../outputs/average_year_2022_2023/quarter_rainfall/Base_JULES/latest_run/'
                                   ],
                                   ['../../outputs/average_year_2022_2023/stom_opt_profit_max/latest_run/',
                                    '../../outputs/average_year_2022_2023/half_rainfall/stom_opt_profit_max/latest_run/',
                                    '../../outputs/average_year_2022_2023/quarter_rainfall/stom_opt_profit_max/latest_run/'
                                   ],
                                   ['../../outputs/average_year_2022_2023/impairment_kmax/latest_run/',
                                    '../../outputs/average_year_2022_2023/half_rainfall/impairment_kmax/latest_run/',
                                    '../../outputs/average_year_2022_2023/quarter_rainfall/impairment_kmax/latest_run/'
                                   ],
                                   ['../../outputs/average_year_2022_2023/impairment_whole_trunk/latest_run/',
                                    '../../outputs/average_year_2022_2023/half_rainfall/impairment_whole_trunk/latest_run/',
                                    '../../outputs/average_year_2022_2023/quarter_rainfall/impairment_whole_trunk/latest_run/',
                                   ]
                                  ]

JULES_average_year_2023_output_files_sets = ['../../outputs/two_average_years_and_2023/Base_JULES/latest_run/',
                                   '../../outputs/two_average_years_and_2023/stom_opt_profit_max/latest_run/',
                                   '../../outputs/two_average_years_and_2023/impairment_kmax/latest_run/',
                                   '../../outputs/two_average_years_and_2023/impairment_whole_trunk/latest_run/'
                                  ]

# Set up the file address for the 2022 average year run files
JULES_2022_average_year_output_files_sets = [['../../outputs/2022_and_two_average_years/Base_JULES/latest_run/',
                                              '../../outputs/2022_and_two_average_years/half_rainfall/Base_JULES/latest_run/',
                                              '../../outputs/2022_and_two_average_years/quarter_rainfall/Base_JULES/latest_run/'
                                              ],
                                              ['../../outputs/2022_and_two_average_years/stom_opt_profit_max/latest_run/',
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

JULES_2_average_years_output_files = ['../../outputs/three_average_years/Base_JULES/latest_run/',
                                      '../../outputs/three_average_years/stom_opt_profit_max/latest_run/',
                                      '../../outputs/three_average_years/impairment_kmax/latest_run/',
                                      '../../outputs/three_average_years/impairment_whole_trunk/latest_run/'
                                     ]

observed_fluxes_average_year_files = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"
observed_fluxes_2022_files = "~/Desktop/JULES/data/Alice_Holt/data/2022_Observed_LE_GPP.csv"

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
                              latent_heat_key,
                              PLC_key = "PLC_pft",
                              Evaporation_key = "Evap",
                              Canopy_evaporation_key = "ECanop",
                              Vegitation_transpiration_key = "TVeg"
                              ):

    # Get the file addresses
    file_addresses = [f for f in os.listdir(file_folder) if (f.endswith('.nc') and 'dump' not in f)]

    if (len(file_addresses) == 0):
        raise ValueError(
            f"No JULES output files found in {file_folder}. "
            f"Please check the folder path and ensure the files are present.")

    # Identify the three years used for each run from the file names
    run_years = get_years_from_filenames(file_addresses)

    # Get the yearly GPP and LE for each run
    yearly_GPP = []
    yearly_LE = []
    end_of_drought_PLC = []
    max_drought_PLC = []

    pre_drought_PLC = []
    max_pre_drought_PLC = []

    post_drought_PLC = []
    max_post_drought_PLC = []

    for i, current_file in enumerate(file_addresses):
        current_data = open_dataset(os.path.join(file_folder, current_file))

        # -- Calculate the yearly GPP and LE --

        if len(current_data.time.values) < 2:
            print(f" Warning: File {current_file} has less than two time steps. Skipping this file.")
            run_years.pop(i)
            continue

        # Drop x and y dimensions if they exist
        if 'x' in current_data.dims:
            current_data = current_data.isel(x=0)
        if 'y' in current_data.dims:
            current_data = current_data.isel(y=0)

        # Reduce to only the PFT 1 data
        if 'pft' in current_data.dims:
            current_data = current_data.isel(pft=0)

        # Calcualte timestep in seconds
        timestep = current_data.time.values[1] - current_data.time.values[0]
        timestep = timestep.astype("timedelta64[s]").astype(int)

        # Grab max drought year PLC and PLC at the end of the drought year (2022)
        if current_data.keys().__contains__(PLC_key):
            # Get the maximum PLC of the drought year
            current_data_drought_year = current_data.sel(time=slice('2022-01-01', '2022-12-31'))
            max_drought_PLC.append(deepcopy(current_data_drought_year[PLC_key].max(dim='time').values))

            # Select the last day of 2022
            current_data_drought_year_final_day = current_data.sel(time=slice('2022-12-31', '2022-12-31'))
            end_of_drought_PLC.append(deepcopy(current_data_drought_year_final_day[PLC_key].max(dim='time').values))


            current_data_drought_year = current_data.sel(time=slice('2021-01-01', '2021-12-31'))
            max_pre_drought_PLC.append(deepcopy(current_data_drought_year[PLC_key].max(dim='time').values))

            # Select the last day of 2021
            current_data_drought_year_final_day = current_data.sel(time=slice('2021-12-31', '2021-12-31'))
            pre_drought_PLC.append(deepcopy(current_data_drought_year_final_day[PLC_key].max(dim='time').values))


            current_data_drought_year = current_data.sel(time=slice('2023-01-01', '2023-12-31'))
            max_post_drought_PLC.append(deepcopy(current_data_drought_year[PLC_key].max(dim='time').values))

            # Select the last day of 2021
            current_data_drought_year_final_day = current_data.sel(time=slice('2023-12-31', '2023-12-31'))
            post_drought_PLC.append(deepcopy(current_data_drought_year_final_day[PLC_key].max(dim='time').values))
        else:
            max_drought_PLC.append(-1)
            end_of_drought_PLC.append(-1)
            pre_drought_PLC.append(-1)
            max_pre_drought_PLC.append(-1)
            post_drought_PLC.append(-1)
            max_post_drought_PLC.append(-1)

        # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
        # kgC -> gC: * 1000
        # s-1 -> timestep-1: * timestep
        current_data[gpp_key] = current_data[gpp_key] * 1000 * timestep

        # Get yearly GPP and LE
        # There is a partial year at the end of the dataset. [:-1] removes this partial year.
        yearly_GPP_current = current_data[gpp_key].groupby("time.year").sum(dim="time").values.flatten()[:-1]
        yearly_LE_current = current_data[latent_heat_key].groupby("time.year").mean(dim="time").values.flatten()[:-1]

        # Store the yearly GPP and LE
        yearly_GPP.append(deepcopy(yearly_GPP_current))
        yearly_LE.append(deepcopy(yearly_LE_current))

        # Close the dataset
        current_data.close()

    return np.asarray(yearly_GPP), np.asarray(yearly_LE), np.asarray(run_years), np.asarray(end_of_drought_PLC), np.asarray(max_drought_PLC), np.asarray(pre_drought_PLC), np.asarray(max_pre_drought_PLC), np.asarray(post_drought_PLC), np.asarray(max_post_drought_PLC)
    # return yearly_GPP, yearly_LE, run_years, end_of_drought_PLC, max_drought_PLC

# -- Get the differences in observed LE and GPP between 2022 and the non-drought years --
observed_fluxes_average_years = pd.read_csv(observed_fluxes_average_year_files, parse_dates=['time'])
observed_fluxes_2022 = pd.read_csv(observed_fluxes_2022_files, parse_dates=['DateTime'])

# Rename the time column in the 2022 data to match the average years data
observed_fluxes_2022 = observed_fluxes_2022.rename(columns={"DateTime": "time"})

# Convert the 2022 GPP from umolC m-2 s-1 to gC m-2 timestep-1
observed_fluxes_average_years['GPP'] = observed_fluxes_average_years['GPP'] * (10**-6) * 12 * (60*30)
observed_fluxes_2022['GPP'] = observed_fluxes_2022['GPP'] * (10**-6) * 12 * (60*30)

# Calculate yearly GPP and LE for the average years
observed_fluxes_average_years['year'] = observed_fluxes_average_years['time'].dt.year
observed_average_years_flux = observed_fluxes_average_years.groupby('year')[['GPP', 'LE']].sum()
observed_average_years_flux['LE'] = observed_fluxes_average_years.groupby('year')[['LE']].mean()

# Calculate GPP and LE for 2022
observed_fluxes_2022['year'] = observed_fluxes_2022['time'].dt.year
observed_2022_flux = observed_fluxes_2022.groupby('year')[['GPP', 'LE']].sum()
observed_2022_flux['LE'] = observed_fluxes_2022.groupby('year')['LE'].mean()

# Reduce average years to selected range
observed_average_years_flux = observed_average_years_flux[(observed_average_years_flux.index >= 1999) &
                                                          (observed_average_years_flux.index <= 2018)]

# Reduce observed data to 2022 and 2023
observed_2023_flux = observed_2022_flux[(observed_2022_flux.index == 2023)]
observed_2022_flux = observed_2022_flux[(observed_2022_flux.index == 2022)]

# Calculate change in GPP between 2022 and average years
observed_change_in_GPP_flux_2022 = observed_2022_flux['GPP'].values[0] - observed_average_years_flux['GPP'].values
observed_change_in_GPP_flux_2022_percentage = (observed_change_in_GPP_flux_2022 / observed_average_years_flux['GPP'].values) * 100

observed_change_in_GPP_flux_2023 = observed_2023_flux['GPP'].values[0] - observed_average_years_flux['GPP'].values
observed_change_in_GPP_flux_2023_percentage = (observed_change_in_GPP_flux_2023 / observed_average_years_flux['GPP'].values) * 100


print("Observed GPP change in 2022 compared to average years:")
print(f" Change in GPP: {np.median(observed_change_in_GPP_flux_2022):.2f} gC m^-2" +
      f" pm: +{np.percentile(observed_change_in_GPP_flux_2022, 84) - np.median(observed_change_in_GPP_flux_2022):.2f} " +
      f"-{np.median(observed_change_in_GPP_flux_2022) - np.percentile(observed_change_in_GPP_flux_2022, 16):.2f} W m^-2")
print(f" Change in GPP: {np.median(observed_change_in_GPP_flux_2022_percentage):.2f} %" +
      f" pm: +{np.percentile(observed_change_in_GPP_flux_2022_percentage, 84) - np.median(observed_change_in_GPP_flux_2022_percentage):.2f} " +
      f"-{np.median(observed_change_in_GPP_flux_2022_percentage) - np.percentile(observed_change_in_GPP_flux_2022_percentage, 16):.2f} %")

print("Observed GPP change in 2023 compared to average years:")
print(f" Change in GPP: {np.median(observed_change_in_GPP_flux_2023):.2f} gC m^-2" +
      f" pm: +{np.percentile(observed_change_in_GPP_flux_2023, 84) - np.median(observed_change_in_GPP_flux_2023):.2f} " +
      f"-{np.median(observed_change_in_GPP_flux_2023) - np.percentile(observed_change_in_GPP_flux_2023, 16):.2f} W m^-2")
print(f" Change in GPP: {np.median(observed_change_in_GPP_flux_2023_percentage):.2f} %" +
      f" pm: +{np.percentile(observed_change_in_GPP_flux_2023_percentage, 84) - np.median(observed_change_in_GPP_flux_2023_percentage):.2f} " +
      f"-{np.median(observed_change_in_GPP_flux_2023_percentage) - np.percentile(observed_change_in_GPP_flux_2023_percentage, 16):.2f} %")


# Calculate change in LE between 2022 and average years
observed_change_in_LE_flux_2022 = observed_2022_flux['LE'].values[0] - observed_average_years_flux['LE'].values
observed_change_in_LE_flux_2022_percentage = (observed_change_in_LE_flux_2022 / observed_average_years_flux['LE'].values) * 100

observed_change_in_LE_flux_2023 = observed_2023_flux['LE'].values[0] - observed_average_years_flux['LE'].values
observed_change_in_LE_flux_2023_percentage = (observed_change_in_LE_flux_2023 / observed_average_years_flux['LE'].values) * 100

print("Observed LE change in 2022 compared to average years:")
print(f" Change in LE: {np.median(observed_change_in_LE_flux_2022):.2f} W m^-2" +
      f" pm: +{np.percentile(observed_change_in_LE_flux_2022, 84) - np.median(observed_change_in_LE_flux_2022):.2f} " +
      f"-{np.median(observed_change_in_LE_flux_2022) - np.percentile(observed_change_in_LE_flux_2022, 16):.2f} W m^-2")
print(f" Change in LE: {np.median(observed_change_in_LE_flux_2022_percentage):.2f} %" +
      f" pm: +{np.percentile(observed_change_in_LE_flux_2022_percentage, 84) - np.median(observed_change_in_LE_flux_2022_percentage):.2f} " +
      f"-{np.median(observed_change_in_LE_flux_2022_percentage) - np.percentile(observed_change_in_LE_flux_2022_percentage, 16):.2f} %")

print("Observed LE change in 2023 compared to average years:")
print(f" Change in LE: {np.median(observed_change_in_LE_flux_2023):.2f} W m^-2" +
      f" pm: +{np.percentile(observed_change_in_LE_flux_2023, 84) - np.median(observed_change_in_LE_flux_2023):.2f} " +
      f"-{np.median(observed_change_in_LE_flux_2023) - np.percentile(observed_change_in_LE_flux_2023, 16):.2f} W m^-2")
print(f" Change in LE: {np.median(observed_change_in_LE_flux_2023_percentage):.2f} %" +
      f" pm: +{np.percentile(observed_change_in_LE_flux_2023_percentage, 84) - np.median(observed_change_in_LE_flux_2023_percentage):.2f} " +
      f"-{np.median(observed_change_in_LE_flux_2023_percentage) - np.percentile(observed_change_in_LE_flux_2023_percentage, 16):.2f} %")

# -- Get the differences in GPP and LE between the drought and non-drought runs --
print("Calculating drought impacts on GPP and LE...")

def calc_differences(drought_output_files_set,
                     non_drought_output_files_set,
                     model_drought_GPP,
                     model_drought_LE,
                     model_drought_differences_GPP,
                     model_drought_differences_LE,
                     model_drought_percentage_differences_GPP,
                     model_drought_percentage_differences_LE,
                     model_drought_max_PLCs,
                     model_drought_end_of_year_PLCs,
                     model_average_run_years,
                     model_pre_drought_PLC,
                     model_max_pre_droought_PLC,
                     model_post_drought_PLC,
                     model_max_post_droought_PLC
                    ):

    for model_index in range(len(drought_output_files_set)):
        print(f"Processing model: {model_labels[model_index]}")

        # -- Process the non-drought runs --
        print(" Processing non-drought runs...")
        average_yearly_GPP, average_yearly_LE, average_run_years, __, __, __, __, __, __ = get_yearly_GPP_and_LE_data(
            non_drought_output_files_set[model_index],
            gpp_key,
            latent_heat_key,
            PLC_key,
            Evaporation_key,
            Canopy_evaporation_key,
            Vegitation_transpiration_key
        )

        # -- Process the drought runs --
        print(" Processing drought runs...")

        drought_GPP = []
        drought_LE  = []

        drought_differences_GPP = []
        drought_differences_LE = []

        drought_percentage_differences_GPP = []
        drought_percentage_differences_LE = []

        drought_max_PLC = []
        drought_end_of_year_PLCs = []

        pre_drought_PLC = []
        max_pre_droought_PLC = []

        post_drought_PLC = []
        max_post_droought_PLC = []

        for drought_run_index in range(len(drought_run_labels)):
            print(f"  Processing drought run: {drought_run_labels[drought_run_index]}")

            print("   Getting yearly GPP and LE data...")
            yearly_GPP, yearly_LE, run_years, end_of_year_PLC, max_drought_year_PLC, pre_drought_year_PLC, max_pre_droought_year_PLC, post_drought_year_PLC, max_post_droought_year_PLC = get_yearly_GPP_and_LE_data(
                drought_output_files_set[model_index][drought_run_index],
                gpp_key,
                latent_heat_key,
                PLC_key,
                Evaporation_key,
                Canopy_evaporation_key,
                Vegitation_transpiration_key
            )

            # Store the yearly GPP and LE for the drought runs
            drought_GPP.append(deepcopy(yearly_GPP))
            drought_LE.append(deepcopy(yearly_LE))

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
                )[0]

                current_drought_run_difference_GPP[average_year_run_index] = \
                    (yearly_GPP[matching_drought_year_run_index]
                     - average_yearly_GPP[average_year_run_index])
                current_drought_run_difference_LE[average_year_run_index] = \
                    (yearly_LE[matching_drought_year_run_index]
                     - average_yearly_LE[average_year_run_index])

            # Store the differences
            drought_differences_GPP.append(deepcopy(current_drought_run_difference_GPP))
            drought_differences_LE.append(deepcopy(current_drought_run_difference_LE))

            # Calculate the percentage differences
            current_drought_run_difference_GPP = (current_drought_run_difference_GPP / average_yearly_GPP) * 100
            current_drought_run_difference_LE = (current_drought_run_difference_LE / average_yearly_LE) * 100

            drought_percentage_differences_GPP.append(deepcopy(current_drought_run_difference_GPP))
            drought_percentage_differences_LE.append(deepcopy(current_drought_run_difference_LE))

            drought_max_PLC.append(max_drought_year_PLC)
            drought_end_of_year_PLCs.append(end_of_year_PLC)

            pre_drought_PLC.append(pre_drought_year_PLC)
            max_pre_droought_PLC.append(max_pre_droought_year_PLC)

            post_drought_PLC.append(post_drought_year_PLC)
            max_post_droought_PLC.append(max_post_droought_year_PLC)

        # -- Store the data --
        shape = [len(drought_GPP)] + list(drought_GPP[0].shape)
        model_drought_GPP.append(deepcopy(np.concat(drought_GPP).reshape(shape)))
        model_drought_LE.append(deepcopy(np.concat(drought_LE).reshape(shape)))

        shape = [len(drought_differences_GPP)] + list(drought_differences_GPP[0].shape)
        model_drought_differences_GPP.append(deepcopy(np.concat(drought_differences_GPP).reshape(shape)))
        model_drought_differences_LE.append(deepcopy(np.concat(drought_differences_LE).reshape(shape)))

        shape = [len(drought_percentage_differences_GPP)] + list(drought_percentage_differences_GPP[0].shape)
        model_drought_percentage_differences_GPP.append(deepcopy(np.concat(drought_percentage_differences_GPP).reshape(shape)))
        model_drought_percentage_differences_LE.append(deepcopy(np.concat(drought_percentage_differences_LE).reshape(shape)))

        shape = [len(average_run_years)] + list(average_run_years[0].shape)
        model_average_run_years.append(deepcopy(np.concat(average_run_years).reshape(shape)))

        shape = [len(drought_max_PLC)] + list(drought_max_PLC[0].shape)
        model_drought_max_PLCs.append(deepcopy(np.concat(drought_max_PLC).reshape(shape)))
        model_drought_end_of_year_PLCs.append(deepcopy(np.concat(drought_end_of_year_PLCs).reshape(shape)))

        shape = [len(pre_drought_PLC)] + list(pre_drought_PLC[0].shape)
        model_pre_drought_PLC.append(deepcopy(np.concat(pre_drought_PLC).reshape(shape)))
        model_max_pre_droought_PLC.append(deepcopy(np.concat(max_pre_droought_PLC).reshape(shape)))

        shape = [len(post_drought_PLC)] + list(post_drought_PLC[0].shape)
        model_post_drought_PLC.append(deepcopy(np.concat(post_drought_PLC).reshape(shape)))
        model_max_post_droought_PLC.append(deepcopy(np.concat(max_post_droought_PLC).reshape(shape)))

    # Convert lists to arrays
    """shape = [len(model_drought_GPP)] + list(model_drought_GPP[0].shape)
    model_drought_GPP = np.concat(model_drought_GPP).reshape(shape)
    model_drought_LE = np.concat(model_drought_LE).reshape(shape)

    shape = [len(model_drought_differences_GPP)] + list(model_drought_differences_GPP[0].shape)
    model_drought_differences_GPP = np.concat(model_drought_differences_GPP).reshape(shape)
    model_drought_differences_LE = np.concat(model_drought_differences_LE).reshape(shape)

    shape = [len(model_drought_differences_GPP)] + list(model_drought_differences_GPP[0].shape)
    model_drought_percentage_differences_GPP = np.concat(model_drought_differences_GPP).reshape(shape)
    model_drought_percentage_differences_LE = np.concat(model_drought_percentage_differences_LE).reshape(shape)

    shape = [len(model_drought_max_PLCs)] + list(model_drought_max_PLCs[0].shape)
    model_drought_max_PLCs = np.concat(model_drought_max_PLCs).reshape(shape)
    model_drought_end_of_year_PLCs = np.concat(model_drought_end_of_year_PLCs).reshape(shape)
"""
    return

model_2022_2023_GPP = []
model_2022_2023_LE  = []

model_2022_2023_differences_GPP = []
model_2022_2023_differences_LE  = []

model_2022_2023_percentage_differences_GPP = []
model_2022_2023_percentage_differences_LE  = []

model_2022_2023_max_PLCs = []
model_2022_2023_end_of_year_PLCs = []

model_average_year_2023_run = []

model_2022_2023_pre_drought_PLC = []
model_2022_2023_max_pre_droought_PLC = []

model_2022_2023_post_drought_PLC = []
model_2022_2023_max_post_droought_PLC = []

calc_differences(JULES_2022_2023_output_files_sets,
                 JULES_average_year_2023_output_files_sets,
                 model_2022_2023_GPP,
                 model_2022_2023_LE,
                 model_2022_2023_differences_GPP,
                 model_2022_2023_differences_LE,
                 model_2022_2023_percentage_differences_GPP,
                 model_2022_2023_percentage_differences_LE,
                 model_2022_2023_max_PLCs,
                 model_2022_2023_end_of_year_PLCs,
                 model_average_year_2023_run,
                 model_2022_2023_pre_drought_PLC,
                 model_2022_2023_max_pre_droought_PLC,
                 model_2022_2023_post_drought_PLC,
                 model_2022_2023_max_post_droought_PLC
                 )

model_2022_average_year_GPP = []
model_2022_average_year_LE  = []

model_2022_average_year_differences_GPP = []
model_2022_average_year_differences_LE  = []

model_2022_average_year_percentage_differences_GPP = []
model_2022_average_year_percentage_differences_LE  = []

model_2022_average_year_max_PLCs = []
model_2022_average_year_end_of_year_PLCs = []

model_average_year_average_year_run = []

model_2022_average_year_pre_drought_PLC = []
model_2022_average_year_max_pre_droought_PLC = []

model_2022_average_year_post_drought_PLC = []
model_2022_average_year_max_post_droought_PLC = []

calc_differences(JULES_2022_average_year_output_files_sets,
                 JULES_2_average_years_output_files,
                 model_2022_average_year_GPP,
                 model_2022_average_year_LE,
                 model_2022_average_year_differences_GPP,
                 model_2022_average_year_differences_LE,
                 model_2022_average_year_percentage_differences_GPP,
                 model_2022_average_year_percentage_differences_LE,
                 model_2022_average_year_max_PLCs,
                 model_2022_average_year_end_of_year_PLCs,
                 model_average_year_average_year_run,
                 model_2022_average_year_pre_drought_PLC,
                 model_2022_average_year_max_pre_droought_PLC,
                 model_2022_average_year_post_drought_PLC,
                 model_2022_average_year_max_post_droought_PLC
                 )


# -- Plot the data --
print("Plotting the data...")

# Plot boxplots for each drought intensity
for drought_run_index in range(len(drought_run_labels)):
    print(f" Plotting drought run: {drought_run_labels[drought_run_index]}")

    print("  Plot differences...")
    # Create figure
    fig, axs = plt.subplots(2, 3, figsize=fig_size, sharex = 'col', sharey = 'row')#, width_ratios = [1 + len(model_labels), len(model_labels)])

    """print(model_2022_2023_differences_GPP)
    print(drought_run_index)
    print([i] for i in range(len(model_labels)))"""

    # Plot GPP differences
    axs[0, 0].boxplot([observed_change_in_GPP_flux_2022] +
                      [model_2022_2023_differences_GPP[i][drought_run_index, :, 1] for i in range(len(model_labels))],
                      widths=0.6)
    axs[0, 1].boxplot([model_2022_2023_differences_GPP[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)
    axs[0, 2].boxplot([model_2022_average_year_differences_GPP[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)

    # Plot LE differences
    axs[1, 0].boxplot([observed_change_in_LE_flux_2022] +
                      [model_2022_2023_differences_LE[i][drought_run_index, :, 1] for i in range(len(model_labels))],
                      widths=0.6)
    axs[1, 1].boxplot([model_2022_2023_differences_LE[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)
    axs[1, 2].boxplot([model_2022_average_year_differences_LE[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)

    # Set titles and labels
    axs[0, 0].set_ylabel("GPP difference (gC m$^{-2}$)")
    axs[1, 0].set_ylabel("Latent energy difference (W m$^{-2}$)")

    axs[0, 0].set_title(f"{drought_run_labels[drought_run_index]}")
    axs[0, 1].set_title("2023")
    axs[0, 2].set_title("Average year post 2022")

    axs[1, 0].set_xticks([1, 2, 3, 4, 5], ["observed"] + model_labels_multi_line)
    axs[1, 1].set_xticks([1, 2, 3, 4], model_labels_multi_line)
    axs[1, 2].set_xticks([1, 2, 3, 4], model_labels_multi_line)

    # Add horizontal lines at zero
    axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[0, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)

    # Remove vertical space between subplots
    plt.subplots_adjust(hspace=0., wspace=0)

    plt.savefig(f"../Plots/average_year_2022_2023/GPP_and_LE_{drought_run_labels[drought_run_index].replace(' ', '_')}_impact_boxplots.png",
                dpi=300,
                bbox_inches='tight')

    plt.close()

    print("  Plot percentage differences...")
    # Create figure
    fig, axs = plt.subplots(2, 3, figsize=fig_size, sharex = 'col', sharey = True)#, width_ratios = [1 + len(model_labels), len(model_labels)])

    # Plot GPP differences
    axs[0, 0].boxplot([observed_change_in_GPP_flux_2022_percentage] +
                      [model_2022_2023_percentage_differences_GPP[i][drought_run_index, :, 1] for i in range(len(model_labels))],
                      widths=0.6)
    axs[0, 1].boxplot([model_2022_2023_percentage_differences_GPP[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)
    axs[0, 2].boxplot([model_2022_average_year_percentage_differences_GPP[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)

    # Plot LE differences
    axs[1, 0].boxplot([observed_change_in_LE_flux_2022_percentage] +
                      [model_2022_2023_percentage_differences_LE[i][drought_run_index, :, 1] for i in range(len(model_labels))],
                      widths=0.6)
    axs[1, 1].boxplot([model_2022_2023_percentage_differences_LE[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)
    axs[1, 2].boxplot([model_2022_average_year_percentage_differences_LE[i][drought_run_index, :, 2] for i in range(len(model_labels))],
                      widths=0.6)

    # Set titles and labels
    axs[0, 0].set_ylabel("GPP difference (%)")
    #axs[0, 1].set_ylabel("GPP difference (%)")
    axs[1, 0].set_ylabel("Latent energy difference (%)")
    #axs[1, 1].set_ylabel("Latent energy difference (%)")

    axs[0, 0].set_title(f"{drought_run_labels[drought_run_index]}")
    axs[0, 1].set_title("2023")
    axs[0, 2].set_title("Average year post 2022")

    axs[1, 0].set_xticks([i for i in range(1, len(model_labels) + 2)], ["observed"] + model_labels_multi_line)
    axs[1, 1].set_xticks([i for i in range(1, len(model_labels) + 1)], model_labels_multi_line)
    axs[1, 2].set_xticks([i for i in range(1, len(model_labels) + 1)], model_labels_multi_line)

    # Add horizontal lines at zero
    axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[0, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
    axs[1, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)

    # Add a,b,c,d labels
    axs[0, 0].text(0.01, 0.93, '(a)', transform=axs[0, 0].transAxes, fontsize=12, fontweight='bold')
    axs[0, 1].text(0.01, 0.93, '(b)', transform=axs[0, 1].transAxes, fontsize=12, fontweight='bold')
    axs[0, 2].text(0.01, 0.93, '(c)', transform=axs[0, 2].transAxes, fontsize=12, fontweight='bold')
    axs[1, 0].text(0.01, 0.93, '(d)', transform=axs[1, 0].transAxes, fontsize=12, fontweight='bold')
    axs[1, 1].text(0.01, 0.93, '(e)', transform=axs[1, 1].transAxes, fontsize=12, fontweight='bold')
    axs[1, 2].text(0.01, 0.93, '(f)', transform=axs[1, 2].transAxes, fontsize=12, fontweight='bold')

    # Remove vertical space between subplots
    plt.subplots_adjust(hspace=0., wspace=0.)

    plt.savefig(
        f"../Plots/average_year_2022_2023/GPP_and_LE_{drought_run_labels[drought_run_index].replace(' ', '_')}_percentage_impact_boxplots.png",
        dpi=300,
        bbox_inches='tight')
    plt.close()

# Plot impact of drought intensity
print(" Plotting impact of drought intensity...")

print("  Plot differences...")

# Create figure
fig, axs = plt.subplots(2, 3, sharex = 'col', sharey = 'row', figsize=(18,8))

# Plot each model
for model_index in range(len(model_labels)):
    # Change in GPP between drought intensities
    axs[0, 0].boxplot([model_2022_2023_differences_GPP[model_index][0, :, 1],
                       model_2022_2023_differences_GPP[model_index][1, :, 1],
                       model_2022_2023_differences_GPP[model_index][2, :, 1]
                       ],
                       positions= [model_index*4 + i for i in range(3)],
                       widths=0.6)
    axs[0, 1].boxplot([model_2022_2023_differences_GPP[model_index][0, :, 2],
                       model_2022_2023_differences_GPP[model_index][1, :, 2],
                       model_2022_2023_differences_GPP[model_index][2, :, 2]
                       ],
                      positions=[model_index*4 + i for i in range(3)],
                      widths=0.6)

    axs[0, 2].boxplot([model_2022_average_year_differences_GPP[model_index][0, :, 2],
                       model_2022_average_year_differences_GPP[model_index][1, :, 2],
                       model_2022_average_year_differences_GPP[model_index][2, :, 2]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)

    # Change in GPP between drought intensities
    axs[1, 0].boxplot([model_2022_2023_differences_LE[model_index][0, :, 1],
                       model_2022_2023_differences_LE[model_index][1, :, 1],
                       model_2022_2023_differences_LE[model_index][2, :, 1]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)
    axs[1, 1].boxplot([model_2022_2023_differences_LE[model_index][0, :, 2],
                       model_2022_2023_differences_LE[model_index][1, :, 2],
                       model_2022_2023_differences_LE[model_index][2, :, 2]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)
    axs[1, 2].boxplot([model_2022_average_year_differences_LE[model_index][0, :, 2],
                       model_2022_average_year_differences_LE[model_index][1, :, 2],
                       model_2022_average_year_differences_LE[model_index][2, :, 2]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)


# Set x-ticks
axs[1, 0].set_xticks([0,1,2, 4,5,6, 8,9,10, 12,13,14],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')
axs[1, 1].set_xticks([0,1,2, 4,5,6, 8,9,10, 12,13,14],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')

axs[1, 2].set_xticks([0,1,2, 4,5,6, 8,9,10, 12,13,14],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')

# Add model labels
axs_1_0_plt_range = axs[1, 0].get_ylim()[1] - axs[1, 0].get_ylim()[0]
axs_1_1_plt_range = axs[1, 1].get_ylim()[1] - axs[1, 1].get_ylim()[0]
axs_1_2_plt_range = axs[1, 2].get_ylim()[1] - axs[1, 2].get_ylim()[0]

for model_index in range(len(model_labels_multi_line)):
    axs[1, 0].text(model_index*4 + 1, axs[1, 0].get_ylim()[0] - axs_1_0_plt_range * 0.25,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)
    axs[1, 1].text(model_index*4 + 1, axs[1, 1].get_ylim()[0] - axs_1_1_plt_range * 0.24,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)
    axs[1, 2].text(model_index * 4 + 1, axs[1, 2].get_ylim()[0] - axs_1_2_plt_range * 0.24,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)

# Set titles and labels
axs[0, 0].set_ylabel("GPP difference (gC m$^{-2}$)")
#axs[0, 1].set_ylabel("GPP difference (gC m$^{-2}$)")
axs[1, 0].set_ylabel("Latent energy difference (W m$^{-2}$)")
#axs[1, 1].set_ylabel("Latent energy difference (W m$^{-2}$)")

axs[0, 0].set_title("Drought year")
axs[0, 1].set_title("2023 Post drought year")

# Add horizontal lines at zero
axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[0, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)

# Remove vertical space between subplots
plt.subplots_adjust(hspace=0., wspace=0.)

plt.savefig(f"../Plots/average_year_2022_2023/GPP_and_LE_drought_intensity_impact_boxplots.png",
            dpi=300,
            bbox_inches='tight')
plt.close()

print("  Plot percentage differences...")

# Create figure
fig, axs = plt.subplots(2, 3, sharex = 'col', sharey = True, figsize=fig_size_intensity_plots)

# Plot each model
for model_index in range(len(model_labels)):
    # Change in GPP between drought intensities
    axs[0, 0].boxplot([model_2022_2023_percentage_differences_GPP[model_index][0, :, 1],
                       model_2022_2023_percentage_differences_GPP[model_index][1, :, 1],
                       model_2022_2023_percentage_differences_GPP[model_index][2, :, 1]
                       ],
                       positions= [model_index*4 + i for i in range(3)],
                       widths=0.6)
    axs[0, 1].boxplot([model_2022_2023_percentage_differences_GPP[model_index][0, :, 2],
                       model_2022_2023_percentage_differences_GPP[model_index][1, :, 2],
                       model_2022_2023_percentage_differences_GPP[model_index][2, :, 2]
                       ],
                      positions=[model_index*4 + i for i in range(3)],
                      widths=0.6)
    axs[0, 2].boxplot([model_2022_average_year_percentage_differences_GPP[model_index][0, :, 2],
                       model_2022_average_year_percentage_differences_GPP[model_index][1, :, 2],
                       model_2022_average_year_percentage_differences_GPP[model_index][2, :, 2]
                       ],
                      positions=[model_index*4 + i for i in range(3)],
                      widths=0.6)

    # Change in GPP between drought intensities
    axs[1, 0].boxplot([model_2022_2023_percentage_differences_LE[model_index][0, :, 1],
                       model_2022_2023_percentage_differences_LE[model_index][1, :, 1],
                       model_2022_2023_percentage_differences_LE[model_index][2, :, 1]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)
    axs[1, 1].boxplot([model_2022_2023_percentage_differences_LE[model_index][0, :, 2],
                       model_2022_2023_percentage_differences_LE[model_index][1, :, 2],
                       model_2022_2023_percentage_differences_LE[model_index][2, :, 2]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)
    axs[1, 2].boxplot([model_2022_average_year_percentage_differences_LE[model_index][0, :, 2],
                       model_2022_average_year_percentage_differences_LE[model_index][1, :, 2],
                       model_2022_average_year_percentage_differences_LE[model_index][2, :, 2]
                       ],
                      positions=[model_index * 4 + i for i in range(3)],
                      widths=0.6)


# Set x-ticks
axs[1, 0].set_xticks([0,1,2, 4,5,6, 8,9,10, 12,13,14],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')
axs[1, 1].set_xticks([0,1,2, 4,5,6, 8,9,10, 12,13,14],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')
axs[1, 2].set_xticks([0,1,2, 4,5,6, 8,9,10, 12,13,14],
                     ["2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall",
                      "2022", "half\nrainfall", "quarter\nrainfall"],
                     rotation = 'vertical')

# Update y range
yrange_min, yrange_max = axs[0,1].get_ylim()
yrange_min = -100.
#axs[0,1].set_ylim(yrange_min, yrange_max)

yrange_min, yrange_max = axs[1,1].get_ylim()
yrange_min = -100.
#axs[1,1].set_ylim(yrange_min, yrange_max)

# Add model labels
axs_1_0_plt_range = axs[1, 0].get_ylim()[1] - axs[1, 0].get_ylim()[0]
axs_1_1_plt_range = axs[1, 1].get_ylim()[1] - axs[1, 1].get_ylim()[0]
axs_1_2_plt_range = axs[1, 2].get_ylim()[1] - axs[1, 2].get_ylim()[0]

for model_index in range(len(model_labels_multi_line)):
    axs[1, 0].text(model_index*4 + 1, axs[1, 0].get_ylim()[0] - axs_1_0_plt_range * 0.25,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)
    axs[1, 1].text(model_index*4 + 1, axs[1, 1].get_ylim()[0] - axs_1_1_plt_range * 0.22,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)
    axs[1, 2].text(model_index*4 + 1, axs[1, 2].get_ylim()[0] - axs_1_2_plt_range * 0.22,
                   model_labels_multi_line[model_index],
                   ha='center', va='top', fontsize=10)

# Set titles and labels
axs[0, 0].set_ylabel("GPP difference (%)")
#axs[0, 1].set_ylabel("GPP difference (%)")
axs[1, 0].set_ylabel("Latent energy difference (%)")
#axs[1, 1].set_ylabel("Latent energy difference (%)")

axs[0, 0].set_title("Drought year")
axs[0, 1].set_title("2023 post-drought")
axs[0, 2].set_title("Average year post-drought")

# Add horizontal lines at zero
axs[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[0, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[0, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axs[1, 2].axhline(0, color='black', linestyle='--', linewidth=0.8)

# Add a,b,c,d labels
axs[0, 0].text(0.01, 0.93, '(a)', transform=axs[0, 0].transAxes, fontsize=12, fontweight='bold')
axs[0, 1].text(0.01, 0.93, '(b)', transform=axs[0, 1].transAxes, fontsize=12, fontweight='bold')
axs[0, 2].text(0.05, 0.93, '(c)', transform=axs[0, 2].transAxes, fontsize=12, fontweight='bold')
axs[1, 0].text(0.01, 0.93, '(d)', transform=axs[1, 0].transAxes, fontsize=12, fontweight='bold')
axs[1, 1].text(0.01, 0.93, '(e)', transform=axs[1, 1].transAxes, fontsize=12, fontweight='bold')
axs[1, 2].text(0.01, 0.93, '(f)', transform=axs[1, 2].transAxes, fontsize=12, fontweight='bold')

# Remove vertical space between subplots
plt.subplots_adjust(hspace=0., wspace=0)

plt.savefig(f"../Plots/average_year_2022_2023/GPP_and_LE_drought_intensity_percentage_impact_boxplots.png",
            dpi=300,
            bbox_inches='tight')
plt.close()

# -- Print result values for paper --
print("Printing drought impact values...")
for model_index in range(len(model_labels)):
    print(f"\nModel: {model_labels[model_index]}")

    for drought_run_index in range(len(drought_run_labels)):
        print(f" Drought run: {drought_run_labels[drought_run_index]}")

        # GPP
        for i, label in enumerate(["Pre-drought year", "Drought year", "2023"]):
            current_data = model_2022_2023_GPP[model_index][drought_run_index, :, i].flatten()
            print(f"  {label} GPP median: {np.median(current_data):.4f} gC m^-2 year-1" +
                  f" pm: +{(np.percentile(current_data, 84) - np.median(current_data)):.1}" +
                  f" -{(np.median(current_data) - np.percentile(current_data, 16)):.1}")

        print("")

        # LE
        for i, label in enumerate(["Pre-drought year", "Drought year", "2023"]):
            current_data = model_2022_2023_LE[model_index][drought_run_index, :, i].flatten()
            print(f"  {label} LE median: {np.median(current_data):.4f} W m^-2" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.1}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.1} W m^-2")

        print("")

        # GPP differences
        for i, label in enumerate(["Drought year", "2023"]):
            current_data = model_2022_2023_differences_GPP[model_index][drought_run_index, :, i + 1].flatten()
            print(f"  {label} GPP difference median: {np.median(current_data):.4f} gC m^-2 year-1" +
                  f" pm: +{(np.percentile(current_data, 84) - np.median(current_data)):.1}" +
                  f" -{(np.median(current_data) - np.percentile(current_data, 16)):.1}")

        current_data = model_2022_average_year_differences_GPP[model_index][drought_run_index, :, 2].flatten()
        print(f"  Average year post-drought GPP difference median: {np.median(current_data):.4f} gC m^-2 year-1" +
              f" pm: +{(np.percentile(current_data, 84) - np.median(current_data)):.1}" +
              f" -{(np.median(current_data) - np.percentile(current_data, 16)):.1}")

        print("")

        # GPP percentage differences
        for i, label in enumerate(["Drought year", "2023"]):
            current_data = model_2022_2023_percentage_differences_GPP[model_index][drought_run_index, :, i + 1].flatten()
            print(f"  {label} GPP percentage difference median: {np.median(current_data):.2f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.1f}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.1f}")

        current_data = model_2022_average_year_percentage_differences_GPP[model_index][drought_run_index, :, 2].flatten()
        print(f"  Average year post-drought GPP percentage difference median: {np.median(current_data):.2f} %" +
              f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.1f}" +
              f" -{np.median(current_data) - np.percentile(current_data, 16):.1f}")

        print("")

        # LE differences
        for i, label in enumerate(["Drought year", "2023"]):
            current_data = model_2022_2023_differences_LE[model_index][drought_run_index, :, i + 1].flatten()
            print(f"  {label} LE difference median: {np.median(current_data):.4f} W m^-2" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.1}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.1}")

        current_data = model_2022_average_year_differences_LE[model_index][drought_run_index, :, 2].flatten()
        print(f"  Average year post-drought LE difference median: {np.median(current_data):.4f} W m^-2" +
              f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.1}" +
              f" -{np.median(current_data) - np.percentile(current_data, 16):.1}")

        print("")

        # LE percentage differences
        for i, label in enumerate(["Drought year", "Post 2023"]):
            current_data = model_2022_2023_percentage_differences_LE[model_index][drought_run_index, :, i + 1].flatten()
            print(f"  {label} LE percentage difference median: {np.median(current_data):.4f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.1}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.1}")

        current_data = model_2022_average_year_percentage_differences_LE[model_index][drought_run_index, :, 2].flatten()
        print(f"  Average year post-drought LE percentage difference median: {np.median(current_data):.4f} %" +
              f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.1}" +
              f" -{np.median(current_data) - np.percentile(current_data, 16):.1}")

        print("")

        # PLC
        for i, label in enumerate(["Drought year"]):
            current_data = model_2022_2023_max_PLCs[model_index][drought_run_index, :].flatten()
            print(f"  {label} mean maximum PLC: {np.median(current_data):.2f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.2f}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.2f} %")

            current_data = model_2022_2023_end_of_year_PLCs[model_index][drought_run_index, :].flatten()
            print(f"  {label} end of year PLC mean: {np.median(current_data):.2f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.2f}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.2f} %")

        # PLC
        for i, label in enumerate(["pre-drought year"]):
            current_data = model_2022_2023_max_pre_droought_PLC[model_index][drought_run_index, :].flatten()
            print(f"  {label} mean maximum PLC: {np.median(current_data):.2f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.2f}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.2f} %")

            current_data = model_2022_2023_pre_drought_PLC[model_index][drought_run_index, :].flatten()
            print(f"  {label} end of year PLC mean: {np.median(current_data):.2f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.2f}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.2f} %")

        # PLC
        for i, label in enumerate(["post-drought year"]):
            current_data = model_2022_2023_max_post_droought_PLC[model_index][drought_run_index, :].flatten()
            print(f"  {label} mean maximum PLC: {np.median(current_data):.2f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.2f}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.2f} %")

            current_data = model_2022_2023_post_drought_PLC[model_index][drought_run_index, :].flatten()
            print(f"  {label} end of year PLC mean: {np.median(current_data):.2f} %" +
                  f" pm: +{np.percentile(current_data, 84) - np.median(current_data):.2f}" +
                  f" -{np.median(current_data) - np.percentile(current_data, 16):.2f} %")

        print("\n\n")

    print("\n\n")

# -- Identify and print the outliers --
if print_outliers:
    print("Identifying and printing outliers...")

    for i, label in enumerate(["Drought year", "Post drought year"]):
        print(f"\n{label}")
        for drought_run_index in range(len(drought_run_labels)):
            print(f"\n Drought run: {drought_run_labels[drought_run_index]}")

            for model_index in range(len(model_labels)):
                print(f"\n  Model: {model_labels[model_index]}")

                # GPP differences
                current_data = model_2022_2023_differences_GPP[model_index][drought_run_index, :, i + 1].flatten()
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
                            print(f"    Run years: {model_average_year_2023_run[model_index][run_id]}, "
                                  f"Outlier value: {current_data[run_id]:.2f} gC m^-2, "
                                  f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")

                # GPP percentage differences
                current_data = model_2022_2023_percentage_differences_GPP[model_index][drought_run_index, :, i + 1].flatten()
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
                            print(f"    Run years: {model_average_year_2023_run[model_index][run_id]}, "
                                  f"Outlier value: {current_data[run_id]:.2f} %, "
                                  f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")

                # LE differences
                current_data = model_2022_2023_differences_LE[model_index][drought_run_index, :, i + 1].flatten()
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
                            print(f"    Run years: {model_average_year_2023_run[model_index][run_id]}, "
                                  f"Outlier value: {current_data[run_id]:.2f} W m-2, "
                                  f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")

                # LE percentage differences
                current_data = model_2022_2023_percentage_differences_LE[model_index][drought_run_index, :, i + 1].flatten()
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
                            print(f"    Run years: {model_average_year_2023_run[model_index][run_id]}, "
                                  f"Outlier value: {current_data[run_id]:.2f} %, "
                                  f" ({'lower' if lower_outlier[run_id] else 'upper'} outlier)")
