import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Observation data files
observation_file_2022 = "~/Desktop/JULES/data/Example met data/Alice_Holt/data/alice_holt_met_data_2022.csv"
observation_file_normal_years = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

smooth_window = 4 # Days

percentile_pairs_values = [[0.05 , 0.95 ],
                           [0.25 , 0.75 ],
                           [0.159, 0.841]]

plot_percentile_pairs = [True, True, False]  # Whether to plot each pair of percentiles
colour_percentile_pairs = ["lightgrey", "grey", "C2"]  # Colours for each pair of percentiles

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

percentile_pairs = []
for pair in percentile_pairs_values:
    lower = observation_data_normal_years.groupby(observation_data_normal_years.index.dayofyear).quantile(pair[0])
    upper = observation_data_normal_years.groupby(observation_data_normal_years.index.dayofyear).quantile(pair[1])
    percentile_pairs.append([lower,upper])


# Remove leap day (366)
median_year = median_year.drop(366)
for i in range(len(percentile_pairs)):
    for percentile in percentile_pairs[i]:
        percentile.drop(366, inplace=True)

# shift the year to 2022
median_year.index = observation_data_2022.index
for percentile_pair in percentile_pairs:
    for percentile in percentile_pair:
        percentile.index = observation_data_2022.index

# -- Split the normal year observation data into separate years --
# Find the start and end dates for the data
start_date = observation_data_normal_years.index.values[0]
end_date = observation_data_normal_years.index.values[-1]

years = np.unique(observation_data_normal_years.index.year)

observation_data_2022 = observation_data_2022.rolling(window=smooth_window, center=True, min_periods = 1).mean()
median_year = median_year.rolling(window=smooth_window, center=True, min_periods = 1).mean()

for i in range(len(percentile_pairs)):
    for j in range(2):
        percentile_pairs[i][j] = percentile_pairs[i][j].rolling(window=smooth_window, center=True, min_periods = 1).mean()

# -- Print 2022 data summary --
print("\n2022 data summary:")
print("Max temperature: ", observation_data_2022["Tmax"].max())
print("Min temperature: ", observation_data_2022["Tmin"].min())
print("Mean temperature: ", observation_data_2022["Tair"].mean())
print("Total rainfall: ", observation_data_2022["Rainf"].iloc[-1])

# -- Print average year data summary --
print("\nMedian year data summary:")
print("Max temperature: ", median_year["Tmax"].max())
print("Min temperature: ", median_year["Tmin"].min())
print("Mean temperature: ", median_year["Tair"].mean())
print(f"Total rainfall: {median_year['Rainf'].iloc[-1]}," +
      f"pm: + {median_year['Rainf'].iloc[-1] - percentile_pairs[2][0]['Rainf'].iloc[-1]:.1f}," +
      f" - {-median_year['Rainf'].iloc[-1] + percentile_pairs[2][1]['Rainf'].iloc[-1]:.1f}"
      )

# -- calculate summer data summary (June, July, August) --
summer_start = pd.Timestamp("2022-6-1")
summer_end = pd.Timestamp("2022-9-1") - pd.Timedelta(days=1)

# -- Print 2022 summer data summary --
print("\n2022 summer data summary:")
print("Max temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tmax"].max())
print("Min temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tmin"].min())
print("Mean temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tair"].mean())
print("Average daily maximum temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tmax"].mean())
print("Total rainfall: ", observation_data_2022.loc[summer_start:summer_end, "Rainf"].iloc[-1] -
      observation_data_2022.loc[summer_start - pd.Timedelta(days=1), "Rainf"]
      )

# -- Print average year summer data summary --
# Reduce average years to summer
observation_data_normal_summer = observation_data_normal_years.loc[(observation_data_normal_years.index.month >= 6)
                                                                 & (observation_data_normal_years.index.month <  9)]

# Calculate the summer statistics for each year
max_temperatures = observation_data_normal_summer.resample("YE")["Tmax"].max()
min_temperatures = observation_data_normal_summer.resample("YE")["Tmin"].min()
mean_temperatures = observation_data_normal_summer.resample("YE")["Tair"].mean()
average_daily_max_temperatures = observation_data_normal_summer.resample("YE")["Tmax"].mean()
total_rainfalls = (observation_data_normal_summer.resample("YE")["Rainf"].last()
                   - observation_data_normal_summer.resample("YE")["Rainf"].first())

print("\nMedian year summer data summary:")
print(f"Max temperature: {np.median(max_temperatures)} " +
      f"pm: + {np.percentile(max_temperatures, 84) - np.median(max_temperatures):.1f}" +
      f" - {np.median(max_temperatures) - np.percentile(max_temperatures, 16):.1f}"
      )

print(f"Min temperature: {np.median(min_temperatures)} " +
      f"pm: + {np.percentile(min_temperatures, 84) - np.median(min_temperatures):.1f}" +
      f" - {np.median(min_temperatures) - np.percentile(min_temperatures, 16):.1f}"
      )

print(f"Mean temperature: {np.median(mean_temperatures)} " +
      f"pm: + {np.percentile(mean_temperatures, 84) - np.median(mean_temperatures):.1f}" +
      f" - {np.median(mean_temperatures) - np.percentile(mean_temperatures, 16):.1f}"
      )
print(f"Average daily maximum temperature: {np.median(average_daily_max_temperatures)} " +
      f"pm: + {np.percentile(average_daily_max_temperatures, 84) - np.median(average_daily_max_temperatures):.1f}" +
      f" - {np.median(average_daily_max_temperatures) - np.percentile(average_daily_max_temperatures, 16):.1f}"
      )
print(f"Total rainfall: {np.median(total_rainfalls)} " +
      f"pm: + {np.percentile(total_rainfalls, 84) - np.median(total_rainfalls):.1f}" +
      f" - {np.median(total_rainfalls) - np.percentile(total_rainfalls, 16):.1f}"
      )

# 2022 rainfall percentage of median year
year_2022_rainfall = (observation_data_2022.loc[summer_start:summer_end, "Rainf"].iloc[-1] -
                      observation_data_2022.loc[summer_start - pd.Timedelta(days=1), "Rainf"])
year_2022_percentage_rainfall = 100 * year_2022_rainfall / total_rainfalls


year_2022_percentage_rainfall_median = np.median(year_2022_percentage_rainfall)
year_2022_percentage_rainfall_positive_error = (np.percentile(year_2022_percentage_rainfall,84)
                                                - year_2022_percentage_rainfall_median)
year_2022_percentage_rainfall_negative_error = (year_2022_percentage_rainfall_median
                                                - np.percentile(year_2022_percentage_rainfall,16))


print("\n2022 rainfall percentage of median year")
print(f"2022 rainfall was {year_2022_percentage_rainfall_median:.1f} " +
      f"^ + {year_2022_percentage_rainfall_positive_error:.1f} " +
      f"_ - {year_2022_percentage_rainfall_negative_error:.1f} % of the median for the period 1999 to 2018")

print(f"precentage reduction in 2022 summer rainfall was {100-year_2022_percentage_rainfall_median:.1f}" +
      f"^ + {year_2022_percentage_rainfall_positive_error:.1f} " +
      f"_ - {year_2022_percentage_rainfall_negative_error:.1f} % compared to the period 1999 to 2018")

exit()

# -- Plot the data --
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Plot average year with standard deviation
axs[0].plot(median_year.index, median_year["Tmax"], color ="black", zorder = 3, label="Median year")
for i in range(len(percentile_pairs)):
    if plot_percentile_pairs[i]:
        axs[0].fill_between(percentile_pairs[i][0].index, percentile_pairs[i][0]["Tmax"], percentile_pairs[i][1]["Tmax"],
                            color = colour_percentile_pairs[i], alpha=0.5, zorder = 2 - i,
                            label=f"{percentile_pairs_values[i][0]*100:.0}th to {percentile_pairs_values[i][1]*100:.0}th percentile"
                            )

axs[1].plot(median_year.index, median_year["Rainf"], color ="black", zorder = 3, label="Median year")
for i in range(len(percentile_pairs)):
    if plot_percentile_pairs[i]:
        axs[1].fill_between(percentile_pairs[i][0].index, percentile_pairs[i][0]["Rainf"], percentile_pairs[i][1]["Rainf"],
                            color = colour_percentile_pairs[i], alpha=0.5, zorder = 2 - i,
                            label=f"{percentile_pairs_values[i][0]*100:.0}th to {percentile_pairs_values[i][1]*100:.0}th percentile"
                            )
# Plot 2022 data
axs[0].plot(observation_data_2022.index, observation_data_2022["Tmax"], color = "blue", zorder = 4, label="2022")
axs[1].plot(observation_data_2022.index, observation_data_2022["Rainf"], color = "blue", zorder = 4, label="2022")

# Format the plot
axs[0].set_ylabel("Maximum daily temperature (C)")
axs[1].set_ylabel("Rainfall (mm)")
axs[0].legend(loc="upper left")
x_range = [pd.Timestamp("2022-1-1"), pd.Timestamp("2023-1-1")]
axs[0].set_xlim(x_range[0], x_range[1])
plt.subplots_adjust(hspace=0)

# Set x-axis to show months
axs[1].set_xticks(pd.date_range(start=x_range[0], end=x_range[1], freq='MS'))
axs[1].set_xticklabels([date.strftime('%b') for date in pd.date_range(start=x_range[0], end=x_range[1], freq='MS')])

plt.savefig("../plots/2022_temp_rain_comparison.png")
plt.close()