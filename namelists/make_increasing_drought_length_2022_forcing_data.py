import xarray
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


# -- Inputs -- #
source_file_2022 = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/UK-Ham_2002-2003_Met.nc"
source_file_other_years = "/Users/jb14389/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.nc"
output_address = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/"

step_size = 35  # days to remove from the start of the drought each year

other_years_range = [2011, 2018]

# -- Load and set up the data -- #
# Load the data
data_2022 = xarray.open_dataset(source_file_2022)
data_other_years = xarray.open_dataset(source_file_other_years)

# -- create repeated 2022 data -- #

five_year_data = data_2022.copy(deep=True)

for i in range(1,6):
    new_year = data_2022.copy(deep=True)

    # Remove rain from the start of the drought
    time_mask = (new_year['time'] >= pd.to_datetime('2022-07-03') - pd.Timedelta(days=step_size*i)) & \
                (new_year['time'] < pd.to_datetime('2022-07-03'))

    new_year['Precip'] = new_year['Precip'].where(~time_mask, 0)
    new_year['Qair'] = new_year['Qair'].where(~time_mask, 0)
    new_year['Tair'] = new_year['Tair'].where(~time_mask, 297)

    # Change the time coordinate to the new year
    new_year = new_year.assign_coords(time=pd.date_range(f'202{2+i}-01-01',
                                                          periods=len(new_year.time),
                                                          freq='30min'))


    five_year_data = xarray.concat([five_year_data, new_year], dim='time')

# Sort the data by time
five_year_data = five_year_data.sortby('time')

def qair_to_vpd(qair, tair, press):

    """

    Qair : float

        specific humidity [kg kg-1]

    tair : float

        air temperature [deg C]

    press : float

        air pressure [Pa]

    """
    PA_TO_KPA = 0.001
    HPA_TO_PA = 100.0

    # saturation vapor pressure (Pa)
    es = HPA_TO_PA * 6.112 * np.exp((17.67 * tair) / (243.5 + tair))

    # vapor pressure
    ea = (qair * press) / (0.622 + (1.0 - 0.622) * qair)

    vpd = (es - ea) #* PA_TO_KPA

    return vpd

vpd = qair_to_vpd(five_year_data['Qair'], five_year_data['Tair'] - 273.15, five_year_data['Psurf'])

fig, axs = plt.subplots(4, 1, figsize=(12, 8), sharex=True)

axs[0].plot(five_year_data['time'], five_year_data['Precip'][:,0,0], label='Precipitation', color='blue')
axs[1].plot(five_year_data['time'], five_year_data['Qair'][:,0,0], label='Qair', color='blue')
axs[2].plot(five_year_data['time'], vpd[:,0,0], label='VPD Martin', color='blue')
axs[3].plot(five_year_data['time'], five_year_data['Tair'][:,0,0]- 273.15, label='Tair', color='blue')

for i in range(6):
    for j in range(len(axs)):
        # Plot the drought start
        axs[j].axvspan(pd.Timestamp("2022-07-03") + pd.DateOffset(years=i) - pd.DateOffset(days=step_size*i),
                    pd.Timestamp("2022-08-16") + pd.DateOffset(years=i),
                    color='grey',
                    linestyle='--',
                    zorder=0,
                    alpha=0.5)

axs[0].set_ylabel('Precipitation (mm day$^{-1}$)')
axs[1].set_ylabel('Qair (kg kg$^{-1}$)')
axs[2].set_ylabel('VPD (Pa)')
axs[3].set_ylabel('Tair (C)')

#axs[0].set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01"))

plt.show()

# save the data
print(f"Saving data for increasing drought lenght.")
five_year_data.to_netcdf(output_address + f"alice_holt_met_data_2022_increasing_drought_length.nc")

# -- add non drought year in front of the drought years -- #

# Make folder if it doesn't exist
# Make the folder if it doesn't exist, or clear it of existing files if it does
if not os.path.exists(output_address + "increasing_drought_length_with_normal_year/"):
    print(f"Creating output directory: {output_address}increasing_drought_length_with_normal_year/")
    os.makedirs(output_address + "increasing_drought_length_with_normal_year/")
else:
    for file in os.listdir(output_address + "increasing_drought_length_with_normal_year/"):
        file_path = os.path.join(output_address + "increasing_drought_length_with_normal_year/", file)
        if os.path.isfile(file_path):
            os.remove(file_path)

# Create each combination of preciding years
for year in range(other_years_range[0], other_years_range[1]):
    print(f"Creating data for {year} followed by increasing drought length years.")

    # Get a copy of the increasing drought length data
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
    print(f"Saving data for {year} followed by increasing drought length years.")
    current_data.to_netcdf(output_address + f"increasing_drought_length_with_normal_year/alice_holt_met_data_2022_increasing_drought_length_pluss_{year}.nc")