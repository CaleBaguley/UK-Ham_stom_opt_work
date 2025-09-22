from xarray import open_dataset
import xarray
import pandas as pd
from matplotlib import pyplot as plt

LAI_source_file = '/Users/jb14389/Desktop/JULES/data/Alice_Holt/lai/UK-Ham_modis_lai_pft.nc'
LAI_one_year_data = open_dataset(LAI_source_file)

# The time column is filled with the same value so we need to fix this.
# NOTE: The +1 and slice are to avoid duplicate indexes
LAI_one_year_data['time'] = pd.date_range(start='1999-01-01',
                                          end = '2000-01-01',
                                          periods=len(LAI_one_year_data['time'])+1)[:-1]

plt.plot(LAI_one_year_data['time'], LAI_one_year_data['lai_pft'][:,0,0], color='green', label='LAI')
plt.show()

# Now we need to create a netCDF file with the LAI data for the years 1999 to 2022
LAI_1999_2022 = LAI_one_year_data.copy()

for i in range(2000, 2023):
    # Update the time column to the current year
    # NOTE: The +1 and slice ar to avoid duplicate indexes
    LAI_one_year_data['time'] = pd.date_range(start=f'{i}-01-01',
                                              end = f'{i+1}-01-01',
                                              periods=len(LAI_one_year_data['time'])+1)[:-1]

    # Concatenate the data
    LAI_1999_2022 = xarray.concat([LAI_1999_2022, LAI_one_year_data.copy()], dim='time')

# Resample to 30 minutes
LAI_1999_2022 = LAI_1999_2022.resample(time='30min').ffill()

# Save the new LAI data for 1999 to 2022
LAI_1999_2022.to_netcdf('AliceHolt_1999-2022_phenology_LAI.nc')