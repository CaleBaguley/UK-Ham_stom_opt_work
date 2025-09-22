"""
Code to extract and format LAI data from Google Earth Engine csv data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the LAI driving file
file = '/Users/jb14389/Desktop/JULES/data/Alice_Holt/lai/Modis_Lai_data/MCD15A3H_Alice_Holt_LAI_1999_2020_Sami.csv'
LAI_data = pd.read_csv(file)

# Reduce data columns
LAI_data['date'] = pd.to_datetime(LAI_data['date'])
LAI_data.set_index('date', inplace=True)
LAI_data = LAI_data[['mean', 'site']]
LAI_data.rename(columns={'mean': 'Lai'}, inplace=True)

# Drop the first row for each site as it is bad data
LAI_data = LAI_data.iloc[len(np.unique(LAI_data['site'])):]

# REduce the data to a single site
site = 'FR-Pue'
site_data = LAI_data[LAI_data['site'] == site]

# Create a set of daily data
site_data_daily = site_data.resample('1D').ffill().bfill()

# Smooth the data by taking the mean of a window of 80 days
window = 80
site_data_daily['Lai'] = site_data_daily['Lai'].rolling(window=window, min_periods=1, center=True).mean()

# Save the data
out_file_address = 'FR_Pue_Lai.csv'
site_data_daily.to_csv(out_file_address)

# Plot the data
plt.scatter(site_data.index, site_data['Lai'], color='green', label = 'Original data')
plt.plot(site_data_daily.index, site_data_daily['Lai'], linewidth = 4, label = 'Smoothed daily data')
plt.xlabel('Date')
plt.ylabel('LAI (m^2 m^-2)')
plt.legend()
plt.show()