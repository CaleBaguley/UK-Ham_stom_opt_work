import xarray
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

smoothing_window = 4  # days

# Plot formatting options
figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 20}
tick_text  = {'labelsize': 20}

# Keys
gpp_key = "GPP"
latent_heat_key = "LE"
beta_key = "fsmc"
psi_root_key = "psi_root_zone_pft"
psi_leaf_key = "psi_leaf_pft"
PLC_key = "PLC_pft"

source_file_other_years = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"
source_file_2022 = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_2022.csv"

# Load the data
data_other_years = pd.read_csv(source_file_other_years)
data_2022 = pd.read_csv(source_file_2022)

data_2022 = data_2022.rename(columns={"DateTime" : "time"})

# Set the DateTime column as datetime objects
data_other_years['time'] = pd.to_datetime(data_other_years['time'])
data_2022['time'] = pd.to_datetime(data_2022['time'])

data_other_years.set_index('time', inplace=True)
data_2022.set_index('time', inplace=True)

# Calculate the daily means for the data
data_other_years_daily = data_other_years.resample('D').mean()
data_2022_daily = data_2022.resample('D').mean()

# Smooth the data using a rolling mean
data_other_years_daily['LE'] = data_other_years_daily['LE'].rolling(window=smoothing_window, center=True, min_periods=1).mean()
data_2022_daily['LE'] = data_2022_daily['LE'].rolling(window=smoothing_window, center=True, min_periods=1).mean()

# Combine the other years into a single year median
data_other_years_daily['dayofyear'] = data_other_years_daily.index.dayofyear
data_average_years_percentiles_005 = data_other_years_daily.groupby('dayofyear').quantile(0.005)
data_average_years_percentiles_16  = data_other_years_daily.groupby('dayofyear').quantile(0.16)
data_average_years_percentiles_50  = data_other_years_daily.groupby('dayofyear').quantile(0.50)
data_average_years_percentiles_84  = data_other_years_daily.groupby('dayofyear').quantile(0.84)
data_average_years_percentiles_995 = data_other_years_daily.groupby('dayofyear').quantile(0.995)

print(data_2022_daily.keys())

# Plot latent energy quantiles
fig, axs = plt.subplots(2, figsize=figsize, sharex=True)

# Plot the average year data
axs[0].fill_between(data_2022_daily.index.values,
                    data_average_years_percentiles_16[gpp_key].values[:-1],
                    data_average_years_percentiles_84[gpp_key].values[:-1],
                    color='lightgrey', label=f"16-84th Percentile Range")

axs[0].plot(data_2022_daily.index.values,
            data_average_years_percentiles_50[gpp_key].values[:-1],
            color='grey', label='Median Average Year', linewidth=2)

# Plot the 2022 run data
"""axs[0].plot(data_2022_daily.index.values,
            data_2022[gpp_key].values,
            linewidth=2)"""

# Plot latent heat
axs[1].fill_between(data_2022_daily.index.values,
                    data_average_years_percentiles_16[latent_heat_key].values[:-1],
                    data_average_years_percentiles_84[latent_heat_key].values[:-1],
                    color='lightgrey', label=f"16-84th Percentile Range")

axs[1].plot(data_2022_daily.index.values,
            data_average_years_percentiles_50[latent_heat_key].values[:-1],
            color='grey', label='Median Average Year', linewidth=2)

axs[1].plot(data_2022_daily.index.values,
            data_2022_daily[latent_heat_key].values,
            linewidth=2)

# Format the plots
axs[0].set_ylabel('GPP\n($gC\ m^{-2}\ day^{-1}$)', wrap=True, **axis_txt)
axs[1].set_ylabel('Latent heat\n($W\ m^{-2}$)', wrap=True, **axis_txt)

plt.subplots_adjust(hspace=0.)

axs[0].set_title("2022 compared to an average year", **title_txt)
axs[0].legend(loc='upper left', **legend_txt)

plt.savefig(f"plots/2022_vs_average_year_observations.png",
            dpi=300, bbox_inches='tight')

plt.close()