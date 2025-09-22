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

# -- Load and set up the data -- #
# Load the data
data_2022 = xarray.open_dataset(source_file_2022)
data_other_years = xarray.open_dataset(source_file_other_years)

# -- create repeated 2022 data -- #
five_year_data = data_2022.copy(deep=True)

for i in range(5):
    new_year = data_2022.copy(deep=True)
    new_year = new_year.assign_coords(time=pd.date_range(f'202{3+i}-01-01',
                                                          periods=len(new_year.time),
                                                          freq='30min'))

    # Increase the VPD by reducing the water content of the air
    new_year['Qair'] = new_year['Qair'] * (0.5**(i+1))

    five_year_data = xarray.concat([five_year_data, new_year], dim='time')

# Sort the data by time
five_year_data = five_year_data.sortby('time')

plt.plot(five_year_data['time'], five_year_data['Qair'][:,0,0], color='blue')
plt.ylabel('Qair (kg kg$^{-1}$)')
plt.show()

# Calculate and plot vpd
Mw = 18.01528  # g/mol, molar mass of water
Ma  = 28.9647  # g/mol, molar mass of dry air

M_bar = Ma / (1 + 0.608* five_year_data['Qair'])

e = (M_bar/Mw) * five_year_data['Qair'] * five_year_data['Psurf']

e_sat = 10 * (6.11 + (five_year_data['Tair'] - 273.15) * (0.44 + (five_year_data['Tair'] - 273.15)))

vpd = e_sat - e

#plt.plot(five_year_data['time'], e_sat[:,0,0], color='green', label='e_sat')
#plt.plot(five_year_data['time'], e[:,0,0], color='blue', label='e')
plt.plot(five_year_data['time'], vpd[:,0,0], color='red')
plt.ylabel('VPD')
plt.show()

# save the data
print(f"Saving data for increasing drought vpd.")
five_year_data.to_netcdf(output_address + f"alice_holt_met_data_2022_increasing_drought_vpd.nc")

# -- add non drought year in front of the drought years -- #

# Make folder if it doesn't exist
# Make the folder if it doesn't exist, or clear it of existing files if it does
if not os.path.exists(output_address + "increasing_drought_VPD_with_normal_year/"):
    print(f"Creating output directory: {output_address}increasing_drought_VPD_with_normal_year/")
    os.makedirs(output_address + "increasing_drought_VPD_with_normal_year/")
else:
    for file in os.listdir(output_address + "increasing_drought_VPD_with_normal_year/"):
        file_path = os.path.join(output_address + "increasing_drought_VPD_with_normal_year/", file)
        if os.path.isfile(file_path):
            os.remove(file_path)

# Create each combination of preciding years
for year in range(other_years_range[0], other_years_range[1]):
    print(f"Creating data for {year} followed by increasing drought VPD years.")

    # Get a copy of the increasing drought VPD data
    current_data = five_year_data.copy(deep=True)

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

    # save the data
    print(f"Saving data for {year} followed by increasing drought VPD years.")
    current_data.to_netcdf(output_address + f"increasing_drought_VPD_with_normal_year/alice_holt_met_data_2022_increasing_drought_VPD_pluss_{year}.nc")