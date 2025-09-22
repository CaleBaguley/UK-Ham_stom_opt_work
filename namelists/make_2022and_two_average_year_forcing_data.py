import xarray
import numpy as np
import pandas as pd

make_2022_plus_one_year = False
make_2022_plus_two_years = True

# -- Inputs -- #
source_file_2022 = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/UK-Ham_2002-2003_Met.nc"
source_file_other_years = "/Users/jb14389/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.nc"
output_address = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/2022_plus_other_years/"
output_address_2_average_years = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/two_average_years/"

# range of years to use inclusive
average_year_range = [2011, 2018]

# -- Load and set up the data -- #
# Load the 2022 data
data_2022 = xarray.open_dataset(source_file_2022)

# Load the other years data
data_other_years = xarray.open_dataset(source_file_other_years)

# reduce the other data to the chosen years
if average_year_range is not None:
    data_other_years = data_other_years.sel(time=slice(str(average_year_range[0]), str(average_year_range[1])))

# rename specific columns to match 2022 data
data_other_years = data_other_years.rename({'Rainf': 'Precip',
                                            'PSurf': 'Psurf'})

# reduce the other data to the columns in the 2022 data
data_other_years = data_other_years[data_2022.keys()]

# -- create and save 2022 plus each year forcing data -- #
years = np.unique(data_other_years.time.dt.year.values)

if make_2022_plus_one_year:
    for year in years:
        # get a copy of the 2022 data
        current_data = data_2022.copy(deep=True)

        # get a copy of the data for the current year
        current_year_data = data_other_years.sel(time=str(year))

        # Change the current year data to 2023
        current_year_data = current_year_data.assign_coords(time = pd.date_range('2023-01-01',
                                                                                 periods=len(current_year_data.time),
                                                                                 freq='30min'))

        # Concatenate the current year onto the 2022 data
        current_data = xarray.concat([current_data, current_year_data], dim='time')

        # Sort the data by time
        current_data = current_data.sortby('time')

        # save the data
        print(f"Saving data for {year}.")
        current_data.to_netcdf(output_address + f"alice_holt_met_data_2022_plus_{year}_filled.nc")

# -- Create and save the combined two normal year forcing data -- #
if make_2022_plus_two_years:
    for year1 in years:
        for year2 in years:
            # get a copy of the 2022 data
            combined_data = data_other_years.sel(time=str(year1)).copy(deep=True)

            # get a copy of the data for the current year
            second_year_data = data_other_years.sel(time=str(year2))

            # Change the current year data to 2023
            second_year_data = second_year_data.assign_coords(time = pd.date_range('2023-01-01',
                                                                                     periods=len(second_year_data.time),
                                                                                     freq='30min'))

            # Concatenate the current year onto the 2022 data
            combined_data = xarray.concat([combined_data, second_year_data], dim='time')

            # Sort the data by time
            combined_data = combined_data.sortby('time')

            # save the data
            print(f"Saving data for {year1} and {year2}.")
            combined_data.to_netcdf(output_address_2_average_years + f"alice_holt_met_data_{year1}_plus_{year2}_filled.nc")