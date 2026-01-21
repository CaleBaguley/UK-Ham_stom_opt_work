import xarray
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# -- Inputs -- #
source_file_2022 = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/UK-Ham_2002-2003_Met.nc"
source_file_other_years = "/Users/jb14389/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.nc"
output_address = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/"

other_years_range = [2011, 2018]

num_years = 3

no_spring_rainfall = True  # If True, sets spring rainfall (March, April, May) to 0 in the drought years

# -- Load and set up the data -- #
# Load the data
data_2022 = xarray.open_dataset(source_file_2022)
data_other_years = xarray.open_dataset(source_file_other_years)

# Rename the precipitation variable in the other years data to match the 2022 data
data_other_years = data_other_years.rename({'Rainf': 'Precip',
                                            'PSurf': 'Psurf'})

# reduce the other data to the chosen years
if other_years_range is not None:
    data_other_years = data_other_years.sel(time=slice(str(other_years_range[0]), str(other_years_range[1])))

# -- create repeated 2022 data -- #
run_years_data = data_2022.copy(deep=True)

for i in range(num_years):
    new_year = data_2022.copy(deep=True)
    new_year = new_year.assign_coords(time=pd.date_range(f'202{3+i}-01-01',
                                                          periods=len(new_year.time),
                                                          freq='30min'))

    # Halve the precipitation for each year
    new_year['Precip'] = new_year['Precip']/(2**(i+1))

    # Set the spring rainfall to 0 for the new year
    if(no_spring_rainfall):
        spring_entries = 3 <= new_year['time.month']
        spring_entries &= new_year['time.month'] <= 5
        new_year['Precip'].loc[spring_entries] = 0

    run_years_data = xarray.concat([run_years_data, new_year], dim='time')

# Sort the data by time
run_years_data = run_years_data.sortby('time')

"""plt.plot(run_years_data['time'], run_years_data['Precip'][:, 0, 0], label='Precipitation', color='blue')
plt.show()"""

# save the data
print(f"Saving data for increasing drought intensity.")
run_years_data.to_netcdf(output_address + f"alice_holt_met_data_2022_increasing_drought_intensity.nc")

# -- add non drought year in front of the drought years -- #

# Make the folder if it doesn't exist, or clear it of existing files if it does
if not os.path.exists(output_address + "increasing_drought_intensity_with_normal_year/"):
    print(f"Creating output directory: {output_address}increasing_drought_intensity_with_normal_year/")
    os.makedirs(output_address + "increasing_drought_intensity_with_normal_year/")
else:
    for file in os.listdir(output_address + "increasing_drought_intensity_with_normal_year/"):
        file_path = os.path.join(output_address + "increasing_drought_intensity_with_normal_year/", file)
        if os.path.isfile(file_path):
            os.remove(file_path)

# Create each combination of preciding years
for year in range(other_years_range[0], other_years_range[1]):
    print(f"Creating data for {year} followed by increasing drought intensity years.")

    # Get a copy of the increasing drought intensity data
    current_data = run_years_data.copy(deep=True)

    # Get a copy of the data for the preceding year
    preceding_year_data = data_other_years.sel(time=str(year)).copy(deep=True)

    # Change the preceding year data to 2021
    preceding_year_data = preceding_year_data.assign_coords(time=pd.date_range('2021-01-01',
                                                                                periods=len(preceding_year_data.time),
                                                                                freq='30min'))

    # Concatenate the year data together
    current_data = xarray.concat([preceding_year_data, current_data], dim='time')

    # Sort the data by time
    current_data = current_data.sortby('time')

    print(f"Data time range: {current_data.time.values[0]} to {current_data.time.values[-1]}")

    # save the data
    print(f"Saving data for {year} followed by increasing drought intensity years.")
    current_data.to_netcdf(output_address + f"increasing_drought_intensity_with_normal_year/alice_holt_met_data_2022_increasing_drought_intensity_pluss_{year}.nc")