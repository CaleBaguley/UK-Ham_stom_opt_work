import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Observation data files
observation_file_2022 = "~/Desktop/JULES/data/Example met data/Alice_Holt/data/alice_holt_met_data_2022.csv"
observation_file_normal_years = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

smooth_window = 4 # Days

# Load the observation data
observation_data_2022 = pd.read_csv(observation_file_2022)
observation_data_normal_years = pd.read_csv(observation_file_normal_years)

# Set index to date time
observation_data_normal_years["time"] = pd.to_datetime(observation_data_normal_years["time"])
observation_data_2022["DateTime"] = pd.to_datetime(observation_data_2022["DateTime"])

observation_data_normal_years.set_index("time", inplace=True)
observation_data_2022.set_index("DateTime", inplace=True)

# Reduce to Tair and Rainf
observation_data_normal_years = observation_data_normal_years[["Tair", "Rainf"]]
observation_data_2022 = observation_data_2022[["Tair", "Rainf"]]

# Convert to daily data
tmp_normal_years = observation_data_normal_years.resample("D").mean()
tmp_2022 = observation_data_2022.resample("D").mean()

tmp_normal_years["Tmax"] = observation_data_normal_years["Tair"].resample("D").max()
tmp_normal_years["Tmin"] = observation_data_normal_years["Tair"].resample("D").min()

tmp_2022["Tmax"] = observation_data_2022["Tair"].resample("D").max()
tmp_2022["Tmin"] = observation_data_2022["Tair"].resample("D").min()

observation_data_normal_years = tmp_normal_years
observation_data_2022 = tmp_2022

# Multiply rainfall data by 24*2 to convert from mm per half hour to mm/day
observation_data_normal_years["Rainf"] = observation_data_normal_years["Rainf"] * 24 * 60 * 60
observation_data_2022["Rainf"] = observation_data_2022["Rainf"] * 24 * 60 * 60

# Make rainfall cumulative for each year
for year in np.unique(observation_data_normal_years.index.year):
    start = pd.Timestamp(year, 1, 1)
    end = pd.Timestamp(year + 1, 1, 1) - pd.Timedelta(days=1)
    observation_data_normal_years.loc[start:end, "Rainf"] = observation_data_normal_years.loc[start:end, "Rainf"].cumsum()

observation_data_2022["Rainf"] = observation_data_2022["Rainf"].cumsum()

# Convert temperature to degrees C
observation_data_normal_years["Tair"] = observation_data_normal_years["Tair"] - 273.15
observation_data_normal_years["Tmax"] = observation_data_normal_years["Tmax"] - 273.15
observation_data_normal_years["Tmin"] = observation_data_normal_years["Tmin"] - 273.15

observation_data_2022["Tair"] = observation_data_2022["Tair"] - 273.15
observation_data_2022["Tmax"] = observation_data_2022["Tmax"] - 273.15
observation_data_2022["Tmin"] = observation_data_2022["Tmin"] - 273.15

# -- print range of years --
years = np.unique(observation_data_normal_years.index.year)
print("Normal years range: ", years[0], " to ", years[-1])

# -- Make the average year --
median_year = observation_data_normal_years.groupby(observation_data_normal_years.index.dayofyear).quantile(0.50)
percentile_25 = observation_data_normal_years.groupby(observation_data_normal_years.index.dayofyear).quantile(0.25)
percentile_75 = observation_data_normal_years.groupby(observation_data_normal_years.index.dayofyear).quantile(0.75)
percentile_05 = observation_data_normal_years.groupby(observation_data_normal_years.index.dayofyear).quantile(0.05)
percentile_95 = observation_data_normal_years.groupby(observation_data_normal_years.index.dayofyear).quantile(0.95)

# shift the year to 2022
median_year = median_year.drop(366)
percentile_25 = percentile_25.drop(366)
percentile_75 = percentile_75.drop(366)
percentile_05 = percentile_05.drop(366)
percentile_95 = percentile_95.drop(366)

median_year.index = observation_data_2022.index
percentile_25.index = observation_data_2022.index
percentile_75.index = observation_data_2022.index
percentile_05.index = observation_data_2022.index
percentile_95.index = observation_data_2022.index

# -- Split the normal year observation data into separate years --
# Find the start and end dates for the data
start_date = observation_data_normal_years.index.values[0]
end_date = observation_data_normal_years.index.values[-1]

years = np.unique(observation_data_normal_years.index.year)

normal_years = []
for year in years:
    start = pd.Timestamp(year, 1, 1)
    end = pd.Timestamp(year + 1, 1, 1) - pd.Timedelta(days=1)
    normal_years.append(observation_data_normal_years[start:end])

# Smooth data
for year in normal_years:
    year["Tair"] = year["Tair"].rolling(window=smooth_window).mean()
    year["Tmax"] = year["Tmax"].rolling(window=smooth_window).mean()
    year["Tmin"] = year["Tmin"].rolling(window=smooth_window).mean()
    year["Rainf"] = year["Rainf"].rolling(window=smooth_window).mean()

observation_data_2022["Tair"] = observation_data_2022["Tair"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
observation_data_2022["Tmax"] = observation_data_2022["Tmax"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
observation_data_2022["Tmin"] = observation_data_2022["Tmin"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
observation_data_2022["Rainf"] = observation_data_2022["Rainf"].rolling(window=smooth_window, center=True, min_periods = 1).mean()

median_year["Tair"] = median_year["Tair"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
median_year["Tmax"] = median_year["Tmax"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
median_year["Tmin"] = median_year["Tmin"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
median_year["Rainf"] = median_year["Rainf"].rolling(window=smooth_window, center=True, min_periods = 1).mean()

percentile_25["Tair"] = percentile_25["Tair"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_25["Tmax"] = percentile_25["Tmax"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_25["Tmin"] = percentile_25["Tmin"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_25["Rainf"] = percentile_25["Rainf"].rolling(window=smooth_window, center=True, min_periods = 1).mean()

percentile_75["Tair"] = percentile_75["Tair"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_75["Tmax"] = percentile_75["Tmax"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_75["Tmin"] = percentile_75["Tmin"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_75["Rainf"] = percentile_75["Rainf"].rolling(window=smooth_window, center=True, min_periods = 1).mean()

percentile_05["Tair"] = percentile_05["Tair"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_05["Tmax"] = percentile_05["Tmax"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_05["Tmin"] = percentile_05["Tmin"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_05["Rainf"] = percentile_05["Rainf"].rolling(window=smooth_window, center=True, min_periods = 1).mean()

percentile_95["Tair"] = percentile_95["Tair"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_95["Tmax"] = percentile_95["Tmax"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_95["Tmin"] = percentile_95["Tmin"].rolling(window=smooth_window, center=True, min_periods = 1).mean()
percentile_95["Rainf"] = percentile_95["Rainf"].rolling(window=smooth_window, center=True, min_periods = 1).mean()

# -- Print 2022 data summary --
print("2022 data summary:")
print("Max temperature: ", observation_data_2022["Tmax"].max())
print("Min temperature: ", observation_data_2022["Tmin"].min())
print("Mean temperature: ", observation_data_2022["Tair"].mean())
print("Total rainfall: ", observation_data_2022["Rainf"].iloc[-1])

# -- Plot the data --
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Plot average year with standard deviation
axs[0].plot(median_year.index, median_year["Tmax"], color ="black", zorder = 3, label="Median year")
axs[0].fill_between(percentile_25.index, percentile_25["Tmax"], percentile_75["Tmax"], color = "grey", zorder = 2, label="25th to 75th percentile")
axs[0].fill_between(percentile_25.index, percentile_05["Tmax"], percentile_95["Tmax"], color = "lightgrey", zorder = 1, label="5th to 95th percentile")

axs[1].plot(median_year.index, median_year["Rainf"], color ="black", zorder = 3, label="Median year")
axs[1].fill_between(percentile_25.index, percentile_25["Rainf"], percentile_75["Rainf"], color = "grey", zorder = 2, label="25th to 75th percentile")
axs[1].fill_between(percentile_25.index, percentile_05["Rainf"], percentile_95["Rainf"], color = "lightgrey", zorder = 1, label="5th to 95th percentile")

# Plot 2022 data
axs[0].plot(observation_data_2022.index, observation_data_2022["Tmax"], color = "blue", zorder = 4, label="2022")
axs[1].plot(observation_data_2022.index, observation_data_2022["Rainf"], color = "blue", zorder = 4, label="2022")

# Plot 2013 data
year_index = np.argwhere(years == 2013)[0][0]
print(year_index)
axs[0].plot(observation_data_2022.index, normal_years[year_index]["Tmax"], color = "red", zorder = 4, label="2013")
axs[1].plot(observation_data_2022.index, normal_years[year_index]["Rainf"], color = "red", zorder = 4, label="2013")

# Format the plot
axs[0].set_ylabel("Maximum daily temperature (C)")
axs[1].set_ylabel("Rainfall (mm)")
axs[0].set_title("2022 temperature and rainfall compared to the median year")
axs[0].legend(loc="upper left")
x_range = [pd.Timestamp("2022-1-1"), pd.Timestamp("2023-1-1")]
axs[0].set_xlim(x_range[0], x_range[1])
plt.subplots_adjust(hspace=0)

# Set x-axis to show months
axs[1].set_xticks(pd.date_range(start=x_range[0], end=x_range[1], freq='MS'))
axs[1].set_xticklabels([date.strftime('%b') for date in pd.date_range(start=x_range[0], end=x_range[1], freq='MS')])


plt.savefig("../plots/2022_temp_rain_comparison.png")
plt.close()