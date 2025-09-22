import xarray
import numpy as np
import pandas as pd

# -- Inputs -- #
source_file_2022 = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/UK-Ham_2002-2003_Met.nc"
output_address = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/"


# -- Load and set up the data -- #
# Load the 2022 data
data_2022 = xarray.open_dataset(source_file_2022)

# -- create repeated 2022 data -- #

five_year_data = data_2022.copy(deep=True)

for i in range(5):
    new_year = data_2022.copy(deep=True)
    new_year = new_year.assign_coords(time=pd.date_range(f'202{3+i}-01-01',
                                                          periods=len(new_year.time),
                                                          freq='30min'))

    five_year_data = xarray.concat([five_year_data, new_year], dim='time')

# Sort the data by time
five_year_data = five_year_data.sortby('time')

# save the data
print(f"Saving data for 2022 repeated.")
five_year_data.to_netcdf(output_address + f"alice_holt_met_data_2022_5_year_repeat.nc")