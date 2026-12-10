import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gamma, norm
from matplotlib.lines import Line2D
import xarray as xr

# Observation data files
observation_file_2022 = "~/Desktop/JULES/data/Example met data/Alice_Holt/data/alice_holt_met_data_2022-2024.csv"
observation_file_normal_years = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

smooth_window = 4 # Days

'''percentile_pairs_values = [[0.05 , 0.95 ],
                           [0.25 , 0.75 ],
                           [0.159, 0.841]]'''

percentile_pairs_values = [[0.05, 0.95]]

plot_percentile_pairs = [True, False, False]  # Whether to plot each pair of percentiles
colour_percentile_pairs = ["lightgrey", "grey", "C2"]  # Colours for each pair of percentiles

# -- cumulative water deficit functions from Martin --
def latent_heat_vaporisation(tair):
    """Latent heat of vaporisation (J kg-1)."""
    return (2.501 - 0.002361 * tair) * 1e6

def le_to_et_mm(LE, dt=1800.0, tair=None):
    """
    Convert latent heat flux (W m-2) to ET (mm per timestep)

    dt = 1800 is 30 min
    """

    if tair is None:
        lv = 2.45e6  # J kg-1
    else:
        lv = latent_heat_vaporisation(tair)

    et = LE * dt / lv

    return et

def calc_pet_fao56(tair, qair, sw_d, ws, lw_d, pressure):
    """
    Daily PET (mm day-1) using FAO56 Penman-Monteith.

    Parameters
    ----------
    tair : degC
    qair : kg kg-1
    sw : MJ m-2 day-1
         incoming shortwave radiation
    ws : m s-1
    pressure : kPa

    Returns
    -------
    PET (mm day-1)
    """

    # saturation vapour pressure
    es = 0.6108 * np.exp((17.27 * tair) / (tair + 237.3))

    # actual vapour pressure
    #ea = es * rh / 100.
    ea = (qair * pressure) / (0.622 + 0.378 * qair)
    delta = (4098.0 * es / ((tair + 237.3) ** 2))
    gamma = 0.000665 * pressure

    albedo = 0.23
    Rns = (1 - albedo) * sw_d

    sigma = 5.67e-8
    epsilon = 0.97
    tair_K = tair + 273.15
    LWup = epsilon * sigma * tair_K**4

    # convert W m-2 to MJ m-2 day-1
    LWup = LWup * 86400.0 / 1e6
    Rnl = lw_d - LWup

    rn = Rns + Rnl


    pet = (
        0.408 * delta * rn
        + gamma * (900.0 / (tair + 273.0))
        * ws * (es - ea)
    ) / (
        delta + gamma * (1.0 + 0.34 * ws)
    )

    return np.clip(pet, a_min =0.0, a_max= None)

# Load the observation data
observation_data_2022 = pd.read_csv(observation_file_2022, parse_dates=["DateTime"], index_col=["DateTime"])
observation_data_normal_years = pd.read_csv(observation_file_normal_years, parse_dates=["time"], index_col=["time"])

# Set index to date time
#observation_data_normal_years["time"] = pd.to_datetime(observation_data_normal_years["time"])
#observation_data_2022["DateTime"] = pd.to_datetime(observation_data_2022["DateTime"])

#observation_data_normal_years.set_index("time", inplace=True)
#observation_data_2022.set_index("DateTime", inplace=True)

# Reduce to relevant columns
observation_data_normal_years = observation_data_normal_years[["Tair", "Rainf", "Qair", "Wind", "Psurf", "Lwdown", "Swdown", "LE"]]
observation_data_2022 = observation_data_2022[["Tair", "Rainf", "Qair", "Wind", "Psurf", "Lwdown", "Swdown", "LE"]]

# Reduce observation data to years 2011 -> 2017
#mask = (observation_data_normal_years.index.year >= 2011) & (observation_data_normal_years.index.year <= 2017)
#observation_data_normal_years = observation_data_normal_years.loc[mask]

observation_data_2023 = observation_data_2022.loc[(observation_data_2022.index.year == 2023)]
observation_data_2022 = observation_data_2022.loc[(observation_data_2022.index.year == 2022)]

# Calculate ET
observation_data_normal_years["ET"] = le_to_et_mm(observation_data_normal_years["LE"],
                                                  dt = 1800,
                                                  tair = observation_data_normal_years["Tair"])

observation_data_2022["ET"] = le_to_et_mm(observation_data_2022["LE"],
                                          dt = 1800,
                                          tair = observation_data_2022["Tair"])



# Convert to daily data
tmp_normal_years = observation_data_normal_years.resample("D").mean()
tmp_2022 = observation_data_2022.resample("D").mean()
tmp_2023 = observation_data_2023.resample("D").mean()

tmp_normal_years["Tmax"] = observation_data_normal_years["Tair"].resample("D").max()
tmp_normal_years["Tmin"] = observation_data_normal_years["Tair"].resample("D").min()
tmp_normal_years["AET"]  = observation_data_normal_years["ET"].resample("D").sum()

tmp_2022["Tmax"] = observation_data_2022["Tair"].resample("D").max()
tmp_2022["Tmin"] = observation_data_2022["Tair"].resample("D").min()
tmp_2022["AET"]  = observation_data_2022["ET"].resample("D").sum()

tmp_2023["Tmax"] = observation_data_2023["Tair"].resample("D").max()
tmp_2023["Tmin"] = observation_data_2023["Tair"].resample("D").min()
"""tmp_2023["AET"]  = observation_data_2023["ET"].resample("D").sum()"""

observation_data_normal_years = tmp_normal_years
observation_data_2022 = tmp_2022
observation_data_2023 = tmp_2023

# Convert pressure
observation_data_normal_years["Psurf"] = observation_data_normal_years["Psurf"]/1000
observation_data_2022["Psurf"] = observation_data_2022["Psurf"]/1000

# Convert radiation W m-2 to MJ m-2 day-1
observation_data_normal_years["Swdown"] = observation_data_normal_years["Swdown"] * 86400.0 / 1e6
observation_data_normal_years["Lwdown"] = observation_data_normal_years["Lwdown"] * 86400.0 / 1e6
observation_data_2022["Swdown"] = observation_data_2022["Swdown"] * 86400.0 / 1e6
observation_data_2022["Lwdown"] = observation_data_2022["Lwdown"] * 86400.0 / 1e6

# Multiply rainfall data by 24*2 to convert from mm per half hour to mm/day
observation_data_normal_years["Rainf"] = observation_data_normal_years["Rainf"] * 24 * 60 * 60
observation_data_2022["Rainf"] = observation_data_2022["Rainf"] * 24 * 60 * 60
observation_data_2023["Rainf"] = observation_data_2023["Rainf"] * 24 * 60 * 60

# Calculate monthly rainfall totals
observation_data_normal_years_monthly = observation_data_normal_years.resample("ME", label='left').sum()
observation_data_2022_monthly = observation_data_2022.resample("ME", label='left').sum()
observation_data_2023_monthly = observation_data_2023.resample("ME", label='left').sum()

observation_data_2022_2023_monthly = pd.concat([observation_data_2022_monthly, observation_data_2023_monthly], axis=0)

# Calculate monthly SPEI
# Fit a gamma distribution to the normal years
SPEI_gamma_alpha, SPEI_gamma_loc, SPEI_gamma_beta = gamma.fit(observation_data_normal_years_monthly["Rainf"].dropna(), floc=0)

# Calculate the CDF for the normal years and 2022
SPEI_gamma_cdf_normal_years = gamma.cdf(observation_data_normal_years_monthly["Rainf"].dropna(), a=SPEI_gamma_alpha, loc=SPEI_gamma_loc, scale=SPEI_gamma_beta)
SPEI_gamma_cdf_2022_2023 = gamma.cdf(observation_data_2022_2023_monthly["Rainf"].dropna(), a=SPEI_gamma_alpha, loc=SPEI_gamma_loc, scale=SPEI_gamma_beta)

# Normalise the CDF using the normal years to get SPEI values
tmp_combined = np.append(SPEI_gamma_cdf_normal_years, SPEI_gamma_cdf_2022_2023)
SPEI_normal_years = norm.ppf(tmp_combined)[:len(SPEI_gamma_cdf_normal_years)]
SPEI_2022_2023 = norm.ppf(tmp_combined)[len(SPEI_gamma_cdf_normal_years):]

# Add back into dataframes
observation_data_normal_years_monthly["SPEI"] = SPEI_normal_years
observation_data_2022_2023_monthly["SPEI"] = SPEI_2022_2023

# Calculate average SPEI for each month
SPEI_normal_years_monthly_median = (observation_data_normal_years_monthly
                                    .groupby(observation_data_normal_years_monthly.index.month)
                                    .quantile(0.50))

SPEI_normal_years_monthly_lower_bound = (observation_data_normal_years_monthly
                                         .groupby(observation_data_normal_years_monthly.index.month)
                                         .quantile(0.16))

SPEI_normal_years_monthly_upper_bound = (observation_data_normal_years_monthly
                                         .groupby(observation_data_normal_years_monthly.index.month)
                                         .quantile(0.84))

# Shift the monthly data to the correct year (2022) and the middle of the month
observation_data_2022_2023_monthly.index = observation_data_2022_2023_monthly.index + pd.DateOffset(days=15)
#observation_data_2022_2023_monthly.index = pd.to_datetime(
#    [f"2022-{observation_data_normal_years_monthly.index.month[i]}-15 00:00:00" for i in range(1,13)], utc=True)

# Make rainfall cumulative for each year
for year in np.unique(observation_data_normal_years.index.year):
    start = pd.Timestamp(year, 1, 1)
    end = pd.Timestamp(year + 1, 1, 1) - pd.Timedelta(days=1)
    observation_data_normal_years.loc[start:end, "Rainf"] = observation_data_normal_years.loc[start:end, "Rainf"].cumsum()

observation_data_2022["Rainf"] = observation_data_2022["Rainf"].cumsum()
observation_data_2023["Rainf"] = observation_data_2023["Rainf"].cumsum()

# Convert temperature to degrees C
observation_data_normal_years["Tair"] = observation_data_normal_years["Tair"] - 273.15
observation_data_normal_years["Tmax"] = observation_data_normal_years["Tmax"] - 273.15
observation_data_normal_years["Tmin"] = observation_data_normal_years["Tmin"] - 273.15

observation_data_2022["Tair"] = observation_data_2022["Tair"] - 273.15
observation_data_2022["Tmax"] = observation_data_2022["Tmax"] - 273.15
observation_data_2022["Tmin"] = observation_data_2022["Tmin"] - 273.15

observation_data_2023["Tair"] = observation_data_2023["Tair"] - 273.15
observation_data_2023["Tmax"] = observation_data_2023["Tmax"] - 273.15
observation_data_2023["Tmin"] = observation_data_2023["Tmin"] - 273.15

# -- Calculate climactic water deficit --

# Calculate PET
observation_data_normal_years["PET"] = calc_pet_fao56(observation_data_normal_years["Tair"],
                                                      observation_data_normal_years["Qair"],
                                                      observation_data_normal_years["Swdown"],
                                                      observation_data_normal_years["Wind"],
                                                      observation_data_normal_years["Lwdown"],
                                                      observation_data_normal_years["Psurf"])

observation_data_2022["PET"] = calc_pet_fao56(observation_data_2022["Tair"],
                                              observation_data_2022["Qair"],
                                              observation_data_2022["Swdown"],
                                              observation_data_2022["Wind"],
                                              observation_data_2022["Lwdown"],
                                              observation_data_2022["Psurf"])

observation_data_normal_years["CWD"] = observation_data_normal_years["PET"] - observation_data_normal_years["AET"]
observation_data_2022["CWD"] = observation_data_2022["PET"] - observation_data_2022["AET"]

print(f"average year min AET = {np.min(observation_data_normal_years['AET'])}")
print(f"2022 min AET = {np.min(observation_data_2022['AET'])}")

print(f"average year min PET = {np.min(observation_data_normal_years['PET'])}")
print(f"2022 min PET = {np.min(observation_data_2022['PET'])}")

print(f"average year min CWD = {np.min(observation_data_normal_years['CWD'])}")
print(f"2022 min CWD = {np.min(observation_data_2022['CWD'])}")

"""plt.plot(observation_data_normal_years.index, observation_data_normal_years["CWD"].rolling(window=smooth_window, center=True, min_periods = 1).mean())
plt.show()"""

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

"""# -- Split the normal year observation data into separate years --
# Find the start and end dates for the data
start_date = observation_data_normal_years.index.values[0]
end_date = observation_data_normal_years.index.values[-1]

years = np.unique(observation_data_normal_years.index.year)
"""

# -- Calculate cumulative climactic water deficit.
Cumulative_CWD_2022 = np.sum(observation_data_2022["CWD"].values)
Cumulative_CWD_average_year = np.sum(median_year["CWD"].values)


observation_data_2022 = observation_data_2022.rolling(window=smooth_window, center=True, min_periods = 1).mean()
observation_data_2023 = observation_data_2023.rolling(window=smooth_window, center=True, min_periods = 1).mean()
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
print("Cumulative CWD = ", Cumulative_CWD_2022, " mm year^-1")

# -- Print average year data summary --
print("\nMedian year data summary:")
print("Max temperature: ", median_year["Tmax"].max())
print("Min temperature: ", median_year["Tmin"].min())
print("Mean temperature: ", median_year["Tair"].mean())
print(f"Total rainfall: {median_year['Rainf'].iloc[-1]}," +
      f"pm: + {median_year['Rainf'].iloc[-1] - percentile_pairs[0][0]['Rainf'].iloc[-1]:.1f}," +
      f" - {-median_year['Rainf'].iloc[-1] + percentile_pairs[0][1]['Rainf'].iloc[-1]:.1f}"
      )
print("Cumulative CWD = ", Cumulative_CWD_average_year, " mm year^-1")

# -- calculate summer data summary (June, July, August) --
summer_start = pd.Timestamp("2022-6-1")
summer_end = pd.Timestamp("2022-9-1") - pd.Timedelta(days=1)

summer_start_2023 = pd.Timestamp("2023-6-1")
summer_end_2023 = pd.Timestamp("2023-9-1") - pd.Timedelta(days=1)

# -- Print 2022 summer data summary --
print("\n2022 summer data summary:")
print("Max temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tmax"].max())
print("Min temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tmin"].min())
print("Mean temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tair"].mean())
print("Average daily maximum temperature: ", observation_data_2022.loc[summer_start:summer_end, "Tmax"].mean())
print("Total rainfall: ", observation_data_2022.loc[summer_start:summer_end, "Rainf"].iloc[-1] -
      observation_data_2022.loc[summer_start - pd.Timedelta(days=1), "Rainf"]
      )

print("\n2023 summer data summary:")
print("Max temperature: ", observation_data_2023.loc[summer_start_2023:summer_end_2023, "Tmax"].max())
print("Min temperature: ", observation_data_2023.loc[summer_start_2023:summer_end_2023, "Tmin"].min())
print("Mean temperature: ", observation_data_2023.loc[summer_start_2023:summer_end_2023, "Tair"].mean())
print("Average daily maximum temperature: ", observation_data_2023.loc[summer_start_2023:summer_end_2023, "Tmax"].mean())
print("Total rainfall: ", observation_data_2023.loc[summer_start_2023:summer_end_2023, "Rainf"].iloc[-1] -
      observation_data_2023.loc[summer_start_2023 - pd.Timedelta(days=1), "Rainf"]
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
year_2022_rainfall_summer = (observation_data_2022.loc[summer_start:summer_end, "Rainf"].iloc[-1] -
                      observation_data_2022.loc[summer_start - pd.Timedelta(days=1), "Rainf"])
year_2022_percentage_rainfall_summer = 100 * year_2022_rainfall_summer / total_rainfalls


year_2022_percentage_rainfall_summer_median = np.median(year_2022_percentage_rainfall_summer)
year_2022_percentage_rainfall_summer_positive_error = (np.percentile(year_2022_percentage_rainfall_summer,84)
                                                - year_2022_percentage_rainfall_summer_median)
year_2022_percentage_rainfall_summer_negative_error = (year_2022_percentage_rainfall_summer_median
                                                - np.percentile(year_2022_percentage_rainfall_summer,16))


print("\n2022 rainfall percentage of median year")
print(f"2022 rainfall was {year_2022_percentage_rainfall_summer_median:.1f} " +
      f"^ + {year_2022_percentage_rainfall_summer_positive_error:.1f} " +
      f"_ - {year_2022_percentage_rainfall_summer_negative_error:.1f} % of the median for the period 1999 to 2018")

print(f"precentage reduction in 2022 summer rainfall was {100-year_2022_percentage_rainfall_summer_median:.1f}" +
      f"^ + {year_2022_percentage_rainfall_summer_positive_error:.1f} " +
      f"_ - {year_2022_percentage_rainfall_summer_negative_error:.1f} % compared to the period 1999 to 2018")

# 2023 rainfall percentage of median year
print(observation_data_2023)
year_2023_rainfall_summer = (observation_data_2023.loc[summer_start_2023:summer_end_2023, "Rainf"].iloc[-1] -
                      observation_data_2023.loc[summer_start_2023 - pd.Timedelta(days=1), "Rainf"])
year_2023_percentage_rainfall_summer = 100 * year_2023_rainfall_summer / total_rainfalls


year_2023_percentage_rainfall_summer_median = np.median(year_2023_percentage_rainfall_summer)
year_2023_percentage_rainfall_summer_positive_error = (np.percentile(year_2023_percentage_rainfall_summer,84)
                                                - year_2023_percentage_rainfall_summer_median)
year_2023_percentage_rainfall_summer_negative_error = (year_2023_percentage_rainfall_summer_median
                                                - np.percentile(year_2023_percentage_rainfall_summer,16))


print("\n2023 rainfall percentage of median year")
print(f"2023 rainfall was {year_2023_percentage_rainfall_summer_median:.1f} " +
      f"^ + {year_2023_percentage_rainfall_summer_positive_error:.1f} " +
      f"_ - {year_2023_percentage_rainfall_summer_negative_error:.1f} % of the median for the period 1999 to 2018")

print(f"precentage reduction in 2023 summer rainfall was {100-year_2022_percentage_rainfall_summer_median:.1f}" +
      f"^ + {year_2023_percentage_rainfall_summer_positive_error:.1f} " +
      f"_ - {year_2023_percentage_rainfall_summer_negative_error:.1f} % compared to the period 1999 to 2018")

# -- Plot the data --
fig, axs = plt.subplots(3, figsize=(10, 8), sharex=True)

# Plot average year with standard deviation
for col in range(2):
    axs[0].plot(median_year.index + np.timedelta64(col*365,"D"), median_year["Tmax"], color ="black", zorder = 3, label="Median year")
    for i in range(len(percentile_pairs)):
        if plot_percentile_pairs[i]:
            axs[0].fill_between(percentile_pairs[i][0].index + np.timedelta64(col*365,"D"), percentile_pairs[i][0]["Tmax"], percentile_pairs[i][1]["Tmax"],
                                color = colour_percentile_pairs[i], alpha=0.5, zorder = 2 - i,
                                label=f"{percentile_pairs_values[i][0]*100:.0}th to {percentile_pairs_values[i][1]*100:.0}th percentile"
                                )

    axs[1].plot(median_year.index + np.timedelta64(col*365,"D"), median_year["Rainf"], color ="black", zorder = 3, label="Median year")
    for i in range(len(percentile_pairs)):
        if plot_percentile_pairs[i]:
            axs[1].fill_between(percentile_pairs[i][0].index + np.timedelta64(col*365,"D"), percentile_pairs[i][0]["Rainf"], percentile_pairs[i][1]["Rainf"],
                                color = colour_percentile_pairs[i], alpha=0.5, zorder = 2 - i,
                                label=f"{percentile_pairs_values[i][0]*100:.0}th to {percentile_pairs_values[i][1]*100:.0}th percentile"
                                )


# Plot 2022 and 2023 data
axs[0].plot(observation_data_2022.index, observation_data_2022["Tmax"], color = "red", zorder = 4, label="2022")
axs[0].plot(observation_data_2023.index, observation_data_2023["Tmax"], color = "red", zorder = 4, label="2022")
axs[1].plot(observation_data_2022.index, observation_data_2022["Rainf"], color = "red", zorder = 4, label="2022")
axs[1].plot(observation_data_2023.index, observation_data_2023["Rainf"], color = "red", zorder = 4, label="2022")


# Plot the SPEI data
# Set colour to red for negative values and blue for positive values
spei_colors = np.where(observation_data_2022_2023_monthly["SPEI"] < 0, "red", "blue")
axs[2].bar(observation_data_2022_2023_monthly.index, observation_data_2022_2023_monthly["SPEI"], width = 0.9*30, color = spei_colors)
axs[2].axhline(0, color = "grey", zorder = 3)

# Add line to denote moderately and severely dry conditions
axs[2].set_ylim(-3, 2)
axs[2].axhline(-1, color = "grey", zorder = 3, linestyle = "--", label = "Moderately dry")
axs[2].axhline(-1.5, color = "grey", zorder = 3, linestyle = "--", label = "Severely dry")

axs[2].text(observation_data_2022_2023_monthly.index[-1] - pd.Timedelta(days=110), -1.4, "Moderately dry", color = "grey", fontsize = 14)
axs[2].text(observation_data_2022_2023_monthly.index[-1] - pd.Timedelta(days=110), -1.9, "Severely dry", color = "grey", fontsize = 14)

# Add vertical line for the start of 2023
axs[0].axvline(pd.Timestamp("2023-01-01"), color = "grey", linestyle = "--", zorder = 3)
axs[1].axvline(pd.Timestamp("2023-01-01"), color = "grey", linestyle = "--", zorder = 3)
axs[2].axvline(pd.Timestamp("2023-01-01"), color = "grey", linestyle = "--", zorder = 3)


# Format the plot
axs[0].set_ylabel("Maximum daily\ntemperature ($C^\circ$)")
axs[1].set_ylabel("Rainfall since January 1st ($\\text{mm}$)")
axs[2].set_ylabel("SPEI-1 ($-$)")
#axs[0].legend(loc="upper left")
x_range = [pd.Timestamp("2022-1-1"), pd.Timestamp("2023-12-30")]
axs[0].set_xlim(x_range[0], x_range[1])
#plt.subplots_adjust(hspace=0)

# Set x-axis to show months
axs[1].set_xticks(pd.date_range(start=x_range[0], end=x_range[1], freq='MS'))
axs[1].set_xticklabels([date.strftime('%b') for date in pd.date_range(start=x_range[0], end=x_range[1], freq='MS')])

# Set y range
axs[0].set_ylim(0, 40)

# Add a,b labels
axs[0].text(0.00, 1.05, '(a)', transform=axs[0].transAxes, fontsize=12, fontweight='bold')
axs[1].text(0.00, 1.05, '(b)', transform=axs[1].transAxes, fontsize=12, fontweight='bold')
axs[2].text(0.00, 1.05, '(c)', transform=axs[2].transAxes, fontsize=12, fontweight='bold')

# Add custom legend to the first subplot
custom_lines = [Line2D([0], [0], color='grey', lw=4, alpha=0.5),
                Line2D([0], [0], color='black', lw=2),
                Line2D([0], [0], color='red', lw=2)]
axs[0].legend(custom_lines,
              ["Tower, 1999-2018, 5th to 95th percentile",
               "Tower, 1999-2018, median",
               "Tower, 2022 - 2023"],
              loc="upper left",
              frameon=False,
              framealpha=0)

# Add rain fall totals to the second subplot
year_2022_rainfall = observation_data_2022["Rainf"].values[-1]
year_2023_rainfall = observation_data_2023["Rainf"].values[-1]
median_year_rainfall = median_year["Rainf"].values[-1]
axs[1].text(0.02, 0.90, f"2022: {year_2022_rainfall:1.0f} mm (Median: {median_year_rainfall:1.0f} mm)", transform=axs[1].transAxes, fontsize=10, fontweight='bold')
axs[1].text(0.52, 0.90, f"2023: {year_2023_rainfall:1.0f} mm (Median: {median_year_rainfall:1.0f} mm)", transform=axs[1].transAxes, fontsize=10, fontweight='bold')

"""# Highlite summer
for i in range(len(axs)):
    axs[i].axvspan(pd.to_datetime("2022-06-01"), pd.to_datetime("2022-10-01"), color="gold", alpha=0.08, zorder=0)
"""
print("Saving figure to: ../plots/2022_temp_rain_comparison.png")
plt.savefig("../plots/2022_temp_rain_comparison.png")
plt.close()