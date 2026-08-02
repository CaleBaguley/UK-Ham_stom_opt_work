import xarray
import numpy as np
import pandas as pd
import os
from matplotlib import pyplot as plt

make_2022_data = False
make_three_average_years_data = True
make_2022_half_rainfall_data = False
make_2022_quarter_rainfall_data = False

# Number of sampled 2nd year per combination of 1st and 3rd year
samples_per_average_year_combination = 2
remove_existing = False

# -- Inputs -- #
source_file_2022 = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/UK-Ham_2022-2024_Met.nc"
source_file_other_years = "/Users/jb14389/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.nc"
output_address = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/2022_and_two_average_years/"
output_address_3_average_years = \
    "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/three_average_years/"
output_address_half_rainfall = \
    "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/2022_and_two_average_years_half_rainfall/"
output_address_quarter_rainfall = \
    "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/2022_and_two_average_years_quarter_rainfall/"

# range of years to use inclusive
average_year_range = [2011, 2017]

# -- Load and set up the data -- #
# Load the 2022 data
print("Loading 2022 data...")
data_2022 = xarray.open_dataset(source_file_2022)

# Load the other years data
print("Loading other years data...")
data_other_years = xarray.open_dataset(source_file_other_years)

# reduce the 2022 data to 2022
data_2022 = data_2022.sel(time=slice("2022-01-01", "2023-01-01"))

# reduce the other data to the chosen years
if average_year_range is not None:
    print(f"Reducing other years data to the range {average_year_range[0]} to {average_year_range[1]}...")
    data_other_years = data_other_years.sel(time=slice(str(average_year_range[0]), str(average_year_range[1])))

# rename specific columns to match 2022 data
data_other_years = data_other_years.rename({'Rainf': 'Precip',
                                            'PSurf': 'Psurf'})

# reduce the other data to the columns in the 2022 data
data_other_years = data_other_years[data_2022.keys()]

# -- create and save 2022 plus each year forcing data -- #
years = np.unique(data_other_years.time.dt.year.values)

if(make_2022_data):
    for year_1 in years:
        for year_3 in years:
            # get a copy of the 2022 data
            year_2022_data = data_2022.copy(deep=True)

            # get a copy of the data for the other years year
            current_year_1_data = data_other_years.sel(time=str(year_1))
            current_year_3_data = data_other_years.sel(time=str(year_3))

            # Change the current year data to 2021 and 2023
            current_year_1_data = current_year_1_data.assign_coords(time = pd.date_range('2021-01-01',
                                                                                         periods=len(
                                                                                             current_year_1_data.time),
                                                                                         freq='30min'))
            current_year_3_data = current_year_3_data.assign_coords(time = pd.date_range('2023-01-01',
                                                                                         periods=len(
                                                                                             current_year_3_data.time),
                                                                                          freq='30min'))

            # Concatenate the year data together
            current_data = xarray.concat([current_year_1_data, year_2022_data, current_year_3_data], dim='time')

            # Sort the data by time
            current_data = current_data.sortby('time')

            # save the data
            print(f"Saving data for {year_1}, 2022, {year_3}.")
            current_data.to_netcdf(output_address
                                   + f"alice_holt_met_data_{year_1}_2022_{year_3}_filled.nc")
else:
    print("Skipping creation of 2022 data.")

# -- Create and save the combined three normal year forcing data -- #
if(make_three_average_years_data):

    # Make the folder if it doesn't exist, or clear it of existing files if it does
    if not os.path.exists(output_address_3_average_years):
        print(f"Creating output directory: {output_address_3_average_years}")
        os.makedirs(output_address_3_average_years)
    else:
        print(f"Folder exists: {output_address_3_average_years}")
        if remove_existing:
            print("Removing existing files...")
            for file in os.listdir(output_address_3_average_years):
                file_path = os.path.join(output_address_3_average_years, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
        else:
            print("Not removing existing files.")

    # Make every combination of the first and last year in the data with a random year in the middle
    selected_combinations = []
    for year_1 in years:
        for year_3 in years:

            # Check for existing files with the same 1st and 3rd year
            existing_files = [f for f in os.listdir(output_address_3_average_years) if
                               f.startswith(f"alice_holt_met_data_{year_1}") and
                               f.endswith(f"{year_3}_filled.nc")]

            # Identify any existing 2nd years from the filenames
            existing_2nd_years = [int(f.split('_')[-3]) for f in existing_files]

            # Get mask to remove existing years from the selection
            nonexisting_years_mask = np.invert(np.isin(years, existing_2nd_years))

            if np.any(nonexisting_years_mask) == False:
                print(f"All combinations for {year_1} and {year_3} already exist. Skipping.")
                continue

            # Select a random year in the middle
            year_2_array = np.random.choice(years[nonexisting_years_mask],
                                            size=samples_per_average_year_combination,
                                            replace=False)
            for year_2 in year_2_array:
                selected_combinations.append([year_1, year_2, year_3])

    for combination in selected_combinations:

        # Extract the years from the combination
        year_1 = combination[0]
        year_2 = combination[1]
        year_3 = combination[2]

        # get a copy of the data for each year
        year_1_data = data_other_years.sel(time=str(year_1))
        year_2_data = data_other_years.sel(time=str(year_2))
        year_3_data = data_other_years.sel(time=str(year_3))

        # Change the year data to 2021, 2022, and 2023
        year_1_data = year_1_data.assign_coords(time = pd.date_range('2021-01-01',
                                                                     periods=len(year_1_data.time),
                                                                     freq='30min'))
        year_2_data = year_2_data.assign_coords(time=pd.date_range('2022-01-01',
                                                                   periods=len(year_2_data.time),
                                                                   freq='30min'))
        year_3_data = year_3_data.assign_coords(time=pd.date_range('2023-01-01',
                                                                   periods=len(year_3_data.time),
                                                                   freq='30min'))

        # Concatenate the year data together
        current_data = xarray.concat([year_1_data, year_2_data, year_3_data], dim='time')

        # Sort the data by time
        current_data = current_data.sortby('time')

        # save the data
        print(f"Saving data for {year_1}, {year_2}, {year_3}.")
        current_data.to_netcdf(output_address_3_average_years
                               + f"alice_holt_met_data_{year_1}_{year_2}_{year_3}_filled.nc")
else:
    print("Skipping creation of three average years data.")

if(make_2022_half_rainfall_data):
    print("Creating 2022 data with half rainfall.")

    # Check the output directory exists, if not create it
    if not os.path.exists(output_address_half_rainfall):
        print(f"Creating output directory: {output_address_half_rainfall}")
        os.makedirs(output_address_half_rainfall)

    # Creat the half rainfall data
    data_2022_half_rain = data_2022.copy(deep=True)

    data_2022_half_rain['Precip'] = data_2022_half_rain['Precip'] / 2.0

    for year_1 in years:
        for year_3 in years:
            # get a copy of the 2022 data
            year_2022_data = data_2022_half_rain.copy(deep=True)

            # get a copy of the data for the other years year
            current_year_1_data = data_other_years.sel(time=str(year_1))
            current_year_3_data = data_other_years.sel(time=str(year_3))

            # Change the current year data to 2021 and 2023
            current_year_1_data = current_year_1_data.assign_coords(time = pd.date_range('2021-01-01',
                                                                                         periods=len(
                                                                                             current_year_1_data.time),
                                                                                         freq='30min'))
            current_year_3_data = current_year_3_data.assign_coords(time = pd.date_range('2023-01-01',
                                                                                         periods=len(
                                                                                             current_year_3_data.time),
                                                                                          freq='30min'))

            # Concatenate the year data together
            current_data = xarray.concat([current_year_1_data, year_2022_data, current_year_3_data], dim='time')

            # Sort the data by time
            current_data = current_data.sortby('time')

            # save the data
            print(f"Saving data for {year_1}, 2022, {year_3}.")
            current_data.to_netcdf(output_address_half_rainfall
                                   + f"alice_holt_met_data_half_rain_{year_1}_2022_{year_3}_filled.nc")
else:
    print("Skipping creation of 2022 data with half rainfall.")


if(make_2022_quarter_rainfall_data):
    print("Creating 2022 data with a quarter rainfall.")

    # Check the output directory exists, if not create it
    if not os.path.exists(output_address_quarter_rainfall):
        print(f"Creating output directory: {output_address_quarter_rainfall}")
        os.makedirs(output_address_quarter_rainfall)

    # Creat the half rainfall data
    data_2022_quarter_rain = data_2022.copy(deep=True)

    data_2022_quarter_rain['Precip'] = data_2022_quarter_rain['Precip'] / 4.0


    for year_1 in years:
        for year_3 in years:
            # get a copy of the 2022 data
            year_2022_data = data_2022_quarter_rain.copy(deep=True)

            # get a copy of the data for the other years year
            current_year_1_data = data_other_years.sel(time=str(year_1))
            current_year_3_data = data_other_years.sel(time=str(year_3))

            # Change the current year data to 2021 and 2023
            current_year_1_data = current_year_1_data.assign_coords(time = pd.date_range('2021-01-01',
                                                                                         periods=len(
                                                                                             current_year_1_data.time),
                                                                                         freq='30min'))
            current_year_3_data = current_year_3_data.assign_coords(time = pd.date_range('2023-01-01',
                                                                                         periods=len(
                                                                                             current_year_3_data.time),
                                                                                          freq='30min'))

            # Concatenate the year data together
            current_data = xarray.concat([current_year_1_data, year_2022_data, current_year_3_data], dim='time')

            # Sort the data by time
            current_data = current_data.sortby('time')

            # save the data
            print(f"Saving data for {year_1}, 2022, {year_3}.")
            current_data.to_netcdf(output_address_quarter_rainfall
                                   + f"alice_holt_met_data_half_rain_{year_1}_2022_{year_3}_filled.nc")
else:
    print("Skipping creation of 2022 data with a quarter rainfall.")