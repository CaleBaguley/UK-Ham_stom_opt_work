from pickle import FALSE

import xarray
import numpy as np
import pandas as pd
import os
from matplotlib import pyplot as plt

make_2022_2023_data = True
make_two_average_years_2023_data = True
make_2022_half_rainfall_data = True
make_2022_quarter_rainfall_data = True

# -- Inputs -- #
source_file_2022_2023 = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/UK-Ham_2022-2024_Met.nc"
source_file_other_years = "/Users/jb14389/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.nc"
output_address = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/average_year_2022_2023/"
output_address_3_average_years = \
    "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/two_average_years_and_2023/"
output_address_half_rainfall = \
    "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/average_year_2022_2023_half_rainfall/"
output_address_quarter_rainfall = \
    "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/average_year_2022_2023_quarter_rainfall/"

# range of years to use inclusive
average_year_range = [2011, 2018]

# -- Load and set up the data -- #
# Load the 2022 data
print("Loading 2022 data...")
data_2022_2023 = xarray.open_dataset(source_file_2022_2023)

#reduce the 2022 data to the chosen years
data_2022_2023 = data_2022_2023.sel(time=slice('2022-01-01', '2023-12-31'))

# Load the other years data
print("Loading other years data...")
data_other_years = xarray.open_dataset(source_file_other_years)

# reduce the other data to the chosen years
if average_year_range is not None:
    print(f"Reducing other years data to the range {average_year_range[0]} to {average_year_range[1]}...")
    data_other_years = data_other_years.sel(time=slice(str(average_year_range[0]), str(average_year_range[1])))

# rename specific columns to match 2022 data
data_other_years = data_other_years.rename({'Rainf': 'Precip',
                                            'PSurf': 'Psurf',})


# reduce the other data to the columns in the 2022 data
data_other_years = data_other_years[data_2022_2023.keys()]

# -- create and save 2022 plus each year forcing data -- #
years = np.unique(data_other_years.time.dt.year.values)

if(make_2022_2023_data):

    # if the folder doesn't exist, create it, if it does exist, clear it of existing files
    if not os.path.exists(output_address):
        print(f"Creating output directory: {output_address}")
        os.makedirs(output_address)
    else:
        print(f"Folder exists: {output_address}")
        print("Removing existing files...")
        for file in os.listdir(output_address):
            file_path = os.path.join(output_address, file)
            if os.path.isfile(file_path):
                os.remove(file_path)

    for year_1 in years:
        # get a copy of the 2022 2023 data
        year_2022_2023_data = data_2022_2023.copy(deep=True)

        # get a copy of the data for the other years year
        current_year_1_data = data_other_years.sel(time=str(year_1))

        # Change the current year data to 2021
        current_year_1_data = current_year_1_data.assign_coords(time = pd.date_range('2021-01-01',
                                                                                     periods=len(
                                                                                         current_year_1_data.time),
                                                                                     freq='30min'))

        # Concatenate the year data together
        current_data = xarray.concat([current_year_1_data, year_2022_2023_data], dim='time')

        # Sort the data by time
        current_data = current_data.sortby('time')

        # save the data
        print(f"Saving data for {year_1}, 2022, 2023.")
        current_data.to_netcdf(output_address
                               + f"alice_holt_met_data_{year_1}_2022_2023_filled.nc")

else:
    print("Skipping creation of 2022 2023 data.")

# -- Create and save the combined three normal year forcing data -- #
if(make_two_average_years_2023_data):

    # Make the folder if it doesn't exist, or clear it of existing files if it does
    if not os.path.exists(output_address_3_average_years):
        print(f"Creating output directory: {output_address_3_average_years}")
        os.makedirs(output_address_3_average_years)
    else:
        print(f"Folder exists: {output_address_3_average_years}")
        print("Removing existing files...")
        for file in os.listdir(output_address_3_average_years):
            file_path = os.path.join(output_address_3_average_years, file)
            if os.path.isfile(file_path):
                os.remove(file_path)

    # Make every combination of years
    selected_combinations = []
    for year_1 in years:
        for year_2 in years:

            # get a copy of the data for each year
            year_1_data = data_other_years.sel(time=str(year_1))
            year_2_data = data_other_years.sel(time=str(year_2))
            year_3_data = data_2022_2023.sel(time=slice('2023-01-01', '2023-12-31'))

            # Change the year data to 2021, 2022, and 2023
            year_1_data = year_1_data.assign_coords(time = pd.date_range('2021-01-01',
                                                                         periods=len(year_1_data.time),
                                                                         freq='30min'))
            year_2_data = year_2_data.assign_coords(time=pd.date_range('2022-01-01',
                                                                       periods=len(year_2_data.time),
                                                                       freq='30min'))

            # Concatenate the year data together
            current_data = xarray.concat([year_1_data, year_2_data, year_3_data], dim='time')

            # Sort the data by time
            current_data = current_data.sortby('time')

            # save the data
            print(f"Saving data for {year_1}, {year_2}, 2023.")
            current_data.to_netcdf(output_address_3_average_years
                                   + f"alice_holt_met_data_{year_1}_{year_2}_2023_filled.nc")
else:
    print("Skipping creation of two average years and 2023 data.")

if(make_2022_half_rainfall_data):
    print("Creating 2022 data with half rainfall.")

    # Check the output directory exists, if not create it
    if not os.path.exists(output_address_half_rainfall):
        print(f"Creating output directory: {output_address_half_rainfall}")
        os.makedirs(output_address_half_rainfall)

    for year_1 in years:
        # get a copy of the 2022 2023 data
        year_2022_2023_data = data_2022_2023.copy(deep=True)

        # Half the rainfall in 2022 only
        year_2022_2023_data['Precip'] = year_2022_2023_data['Precip'].where(year_2022_2023_data['time.year'] != 2022,
                                                                            year_2022_2023_data['Precip'] / 2.0)

        # get a copy of the data for the other years year
        current_year_1_data = data_other_years.sel(time=str(year_1))

        # Change the current year data to 2021
        current_year_1_data = current_year_1_data.assign_coords(time=pd.date_range('2021-01-01',
                                                                                   periods=len(
                                                                                       current_year_1_data.time),
                                                                                   freq='30min'))

        # Concatenate the year data together
        current_data = xarray.concat([current_year_1_data, year_2022_2023_data], dim='time')

        # Sort the data by time
        current_data = current_data.sortby('time')

        # save the data
        print(f"Saving data for {year_1}, 2022, 2023.")
        current_data.to_netcdf(output_address_half_rainfall
                               + f"alice_holt_met_data_{year_1}_2022_2023_filled_half_rain.nc")

else:
    print("Skipping creation of 2022 data with half rainfall.")


if(make_2022_quarter_rainfall_data):
    print("Creating 2022 data with a quarter rainfall.")

    # Check the output directory exists, if not create it
    if not os.path.exists(output_address_quarter_rainfall):
        print(f"Creating output directory: {output_address_quarter_rainfall}")
        os.makedirs(output_address_quarter_rainfall)

    for year_1 in years:
        # get a copy of the 2022 2023 data
        year_2022_2023_data = data_2022_2023.copy(deep=True)

        # Half the rainfall in 2022
        year_2022_2023_data['Precip'] = year_2022_2023_data['Precip'].where(year_2022_2023_data['time.year'] != 2022,
                                                                            year_2022_2023_data['Precip'] / 4.0)

        # get a copy of the data for the other years year
        current_year_1_data = data_other_years.sel(time=str(year_1))

        # Change the current year data to 2021
        current_year_1_data = current_year_1_data.assign_coords(time=pd.date_range('2021-01-01',
                                                                                   periods=len(
                                                                                       current_year_1_data.time),
                                                                                   freq='30min'))

        # Concatenate the year data together
        current_data = xarray.concat([current_year_1_data, year_2022_2023_data], dim='time')

        # Sort the data by time
        current_data = current_data.sortby('time')

        # save the data
        print(f"Saving data for {year_1}, 2022, 2023.")
        current_data.to_netcdf(output_address_quarter_rainfall
                               + f"alice_holt_met_data_{year_1}_2022_2023_filled_quarter_rain.nc")
else:
    print("Skipping creation of 2022 data with a quarter rainfall.")