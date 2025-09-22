from xarray import open_dataset
import xarray
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np

plot = True

# Load the LAI driving file
LAI_source_file = '/Users/jb14389/Desktop/JULES/data/Alice_Holt/lai/Modis_Lai_data/MCD15A3H_Alice_Holt_LAI_1999_2020_Sami_V2.csv'
LAI_data = pd.read_csv(LAI_source_file)

# Set the date as the index
LAI_data['date'] = pd.to_datetime(LAI_data['date'], format='%Y-%m-%dT%H:%M:%S')
LAI_data.set_index('date', inplace=True)

# Select only the Straits enclosure data
LAI_data = LAI_data[LAI_data['site'] == 'Straits enclosure']

LAI_data = LAI_data['mean']
LAI_data = LAI_data.rename({'mean':'lai'})

# Drop the first row as it is garbage
LAI_data = LAI_data[1:]

# PLot the LAI data
if(plot):
    plt.scatter(LAI_data.index, LAI_data.values)
    plt.xlabel('Date')
    plt.ylabel('LAI (m^2 m^-2)')
    plt.show()

# Resample to daily data
LAI_data = LAI_data.resample('1D').ffill(limit=1)


if(plot):
    # Identify locations of missing data
    nan_indecies = np.where(LAI_data.isnull())[0]

    # Plot histogram of missing data
    fig = plt.hist(LAI_data.index[nan_indecies], pd.date_range(start='2002-01-01', end='2020-01-01', periods=32+1))

    plt.xlabel('Date')
    plt.ylabel('Number of missing days per quarter')
    plt.show()

# -- Calculate the average year.
LAI_average_year = LAI_data.groupby([LAI_data.index.month, LAI_data.index.day],
                                    group_keys=True).agg(lambda x: np.mean(x))

# Fix the index
times = pd.to_datetime([f"2000-{x[0]:02}-{x[1]:02}" for x in LAI_average_year.index], format='%Y-%m-%d')
LAI_average_year.index = times

# Plot the average year
if(plot):
    plt.scatter(LAI_average_year.index, LAI_average_year.values)
    plt.xlabel('Year')
    plt.ylabel('LAI (m^2 m^-2)')
    plt.show()

# If we want to smooth the data we need to add a year on ether side of the data.
# This is necessary as the start and end of the year will be smoothed with the data from the other side.

# Add a year to the start and end of the data
tmp_data = LAI_average_year.copy()
tmp_data.index = tmp_data.index - pd.DateOffset(years=1)
LAI_average_year = pd.concat([tmp_data, LAI_average_year])
tmp_data.index = tmp_data.index + pd.DateOffset(years=2)
LAI_average_year = pd.concat([LAI_average_year, tmp_data])

# Sort the data as it is now out of order
LAI_average_year = LAI_average_year.sort_index()

if(plot):
    plt.scatter(LAI_average_year.index, LAI_average_year.values)
    plt.xlabel('Year')
    plt.ylabel('LAI (m^2 m^-2)')
    plt.show()

# Fill the missing data using interpolation
LAI_average_year = LAI_average_year.interpolate(method='time')

# Plot the data
if(plot):
    plt.scatter(LAI_average_year.index, LAI_average_year.values)
    plt.xlabel('Year')
    plt.ylabel('LAI (m^2 m^-2)')
    plt.show()

# Make a smoothed version of the data
LAI_average_year_smoothed = LAI_average_year.rolling(window=100, center=True).mean()

# Plot the data
if(True):
    plt.scatter(LAI_average_year.index, LAI_average_year.values, s = 30)
    plt.plot(LAI_average_year_smoothed.index, LAI_average_year_smoothed.values, c = 'red', linewidth=4)
    plt.xlabel('Year')
    plt.ylabel('LAI (m^2 m^-2)')
    plt.show()