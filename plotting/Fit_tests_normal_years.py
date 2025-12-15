from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt
from xarray import open_dataset
import pandas as pd
import xarray as xr

import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Settings --
# Confidence interval for the bootstrap
confidence_interval = 0.64
bootstrap_resamples = 1000

# -- Source files --
observation_file_normal_years = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"

# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               plot_experimental_run=False)

# -- Load the observed GPP and LE --
print("Loading observation data...")
observation_data = pd.read_csv(observation_file_normal_years)

observation_data = observation_data.rename(columns={"time": "DateTime"})

# Reduce to key observation data
observation_data = observation_data[["DateTime", "GPP", "LE" ]]

# Convert the date to a datetime object
observation_data['time'] = pd.to_datetime(observation_data['DateTime'])

# Set time as the index
observation_data = observation_data.set_index('time')
observation_data = observation_data.drop(columns=["DateTime"])

# Convert to xarray
observation_data = observation_data.to_xarray()

# Convert GPP units to umol m-2 s-1 to gC m-2 s-1
observation_data["GPP"] = observation_data["GPP"] * 1e-6 * 12.01

# -- Load the JULES output files --
print("Loading JULES output data...")
Combined_data = deepcopy(observation_data)

for i, file in enumerate(JULES_output_files):
    # Load the current file
    current_array = open_dataset(file)

    # Squeeze out the x and y dimensions
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)

    # Reduce to the first PFT only
    current_array = current_array.sel(pft=0)

    # Reduce to GPP and LE only
    current_array = current_array[["GPP", "Qle"]]

    # rename Qle to LE for consistency with observation data
    current_array = current_array.rename({"Qle": "LE"})

    # Convert GPP units to kgC m-2 s-1 to gC m-2 s-1
    current_array["GPP"] = current_array["GPP"] * 1000

    # Change the column names to include the label
    current_array = current_array.rename({"GPP": "GPP_" + labels[i],
                                          "LE": "LE_" + labels[i]})

    # Round to the nearest half hour to match observation data
    current_array['time'] = pd.to_datetime(current_array['time'].values)
    current_array['time'] = current_array['time'].dt.round('30min')

    # Combine with the combined data
    Combined_data = xr.merge([Combined_data, current_array])

# Reduce to normal years [2011:2018)
Combined_data = Combined_data.sel(time=slice("2011-01-01", "2017-12-31"))

# Drop any rows with NaN values
Combined_data = Combined_data.dropna(dim="time", how="any")

# -- Create mean GPP and LE model --
# If we just used th mean GPP and LE from the observations as a model
# what is the RMSE?

Combined_data["GPP_Mean_Model"] = Combined_data["GPP"].mean(dim="time")
Combined_data["LE_Mean_Model"] = Combined_data["LE"].mean(dim="time")

labels.append("Mean_Model")
data_colours.append("grey")

# -- Calculate RMSE with bootstrap confidence intervals --

# to save multiple calculations calculate the differences squared for each entry and store in the dataframe
for i, label in enumerate(labels):
    Combined_data["Diff_squared_GPP_" + label] = (Combined_data["GPP_" + label] - Combined_data["GPP"])**2
    Combined_data["Diff_squared_LE_" + label] = (Combined_data["LE_" + label] - Combined_data["LE"])**2

    Combined_data["Diff_squared_percentile_GPP_" + label] = ( 100*(Combined_data["GPP_" + label] - Combined_data["GPP"])
                                                              / Combined_data["GPP"] )**2
    Combined_data["Diff_squared_percentile_LE_" + label] =  ( 100*(Combined_data["LE_" + label] - Combined_data["LE"])
                                                              / Combined_data["LE"] )**2


def rmse_bootstrap(square_differences, n_resamples=1000, ci=0.95):

    rmse = np.sqrt(np.mean(square_differences))

    # Bootstrap the RMSE
    samples = np.random.choice(square_differences.values, size=(n_resamples, len(square_differences)), replace=True)
    rmse_samples = np.sqrt(np.mean(samples, axis=1))

    lower_bound = np.percentile(rmse_samples, (1 - ci) / 2 * 100)
    upper_bound = np.percentile(rmse_samples, (1 + ci) / 2 * 100)

    return rmse, lower_bound, upper_bound

# Calculate RMSE for each model
for i, label in enumerate(labels):
    rmse_gpp, lower_gpp, upper_gpp = rmse_bootstrap(Combined_data["Diff_squared_GPP_" + label],
                                                    ci = confidence_interval,
                                                    n_resamples=bootstrap_resamples)
    rmse_le, lower_le, upper_le = rmse_bootstrap(Combined_data["Diff_squared_LE_" + label],
                                                 ci = confidence_interval,
                                                 n_resamples=bootstrap_resamples)

    rmse_percentile_gpp, lower_percentile_gpp, upper_percentile_gpp = rmse_bootstrap(Combined_data["Diff_squared_percentile_GPP_" + label],
                                                                                     ci= confidence_interval,
                                                                                     n_resamples=bootstrap_resamples)
    rmse_percentile_le, lower_percentile_le, upper_percentile_le = rmse_bootstrap(Combined_data["Diff_squared_percentile_LE_" + label],
                                                                                  ci= confidence_interval,
                                                                                  n_resamples=bootstrap_resamples)

    print(f"Model: {label}")
    print(f"  GPP RMSE: {rmse_gpp:.4f} gC m-2 s-1 ({confidence_interval*100}% CI: {lower_gpp:.4f} -> {upper_gpp:.4f})")
    print(f"  LE RMSE: {rmse_le:.4f} W m-2 ({confidence_interval*100}% CI: {lower_le:.4f} -> {upper_le:.4f})")
    print(f"  GPP Percentile RMSE: {rmse_percentile_gpp:.4f} ({confidence_interval*100}% CI: {lower_percentile_gpp:.4f} -> {upper_percentile_gpp:.4f})")
    print(f"  LE Percentile RMSE: {rmse_percentile_le:.4f} ({confidence_interval*100}% CI: {lower_percentile_le:.4f} -> {upper_percentile_le:.4f})")

    print("")

# Plot yearly rmse for each model
print("Plotting yearly RMSE...")

years = np.arange(2011, 2018)
years_dt = pd.to_datetime([f"{year}-01-01" for year in years])
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for i, label in enumerate(labels):
    yearly_rmse_gpp = []
    yearly_rmse_gpp_lb = []
    yearly_rmse_gpp_ub = []

    yearly_rmse_le = []
    yearly_rmse_le_lb = []
    yearly_rmse_le_ub = []

    for year in years:
        yearly_data = Combined_data.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))

        rmse_gpp, rmse_gpp_lb, rmse_gpp_ub = rmse_bootstrap(yearly_data["Diff_squared_GPP_" + label],
                                                            ci = confidence_interval,
                                                            n_resamples=bootstrap_resamples)
        rmse_le, rmse_le_lb, rmse_le_ub = rmse_bootstrap(yearly_data["Diff_squared_LE_" + label],
                                                         ci = confidence_interval,
                                                         n_resamples=bootstrap_resamples)

        yearly_rmse_gpp.append(rmse_gpp)
        yearly_rmse_gpp_lb.append(rmse_gpp_lb)
        yearly_rmse_gpp_ub.append(rmse_gpp_ub)

        yearly_rmse_le.append(rmse_le)
        yearly_rmse_le_lb.append(rmse_le_lb)
        yearly_rmse_le_ub.append(rmse_le_ub)

    axs[0].errorbar(years_dt, yearly_rmse_gpp, yerr=[np.array(yearly_rmse_gpp)-np.array(yearly_rmse_gpp_lb),
                                                  np.array(yearly_rmse_gpp_ub)-np.array(yearly_rmse_gpp)],
                    label=label, color=data_colours[i], capsize=5, marker='o')
    axs[1].errorbar(years_dt, yearly_rmse_le, yerr=[np.array(yearly_rmse_le)-np.array(yearly_rmse_le_lb),
                                                  np.array(yearly_rmse_le_ub)-np.array(yearly_rmse_le)],
                    label=label, color=data_colours[i], capsize=5, marker='o')

plt.subplots_adjust(hspace=0.0)
axs[0].set_ylabel('GPP RMSE (gC m$^{-2}$ s$^{-1}$)')
axs[1].set_ylabel('LE RMSE (W m$^{-2}$)')
axs[1].set_xlabel('')

plt.savefig("plots/Yearly_RMSE_normal_years.png")
plt.close()

# -- Plot RMSE timeries per month --
print("Plotting monthly RMSE time series monthly...")

sample_periods_dt = pd.date_range(start="2011-01-01", end="2017-12-31", freq='MS')

fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for i, label in enumerate(labels):
    monthly_rmse_gpp = []
    monthly_rmse_gpp_lb = []
    monthly_rmse_gpp_ub = []

    monthly_rmse_le = []
    monthly_rmse_le_lb = []
    monthly_rmse_le_ub = []

    for j in range(len(sample_periods_dt)):
        monthly_data = Combined_data.sel(time=slice(sample_periods_dt[j],
                                                    sample_periods_dt[j] + pd.DateOffset(months=1) - pd.DateOffset(days=1)
                                                    )
                                         )

        rmse_gpp, rmse_gpp_lb, rmse_gpp_ub = rmse_bootstrap(monthly_data["Diff_squared_GPP_" + label],
                                                            ci = confidence_interval,
                                                            n_resamples=bootstrap_resamples)
        rmse_le, rmse_le_lb, rmse_le_ub = rmse_bootstrap(monthly_data["Diff_squared_LE_" + label],
                                                         ci = confidence_interval,
                                                         n_resamples=bootstrap_resamples)

        monthly_rmse_gpp.append(rmse_gpp)
        monthly_rmse_gpp_lb.append(rmse_gpp_lb)
        monthly_rmse_gpp_ub.append(rmse_gpp_ub)

        monthly_rmse_le.append(rmse_le)
        monthly_rmse_le_lb.append(rmse_le_lb)
        monthly_rmse_le_ub.append(rmse_le_ub)

    axs[0].errorbar(sample_periods_dt, monthly_rmse_gpp, yerr=[np.array(monthly_rmse_gpp)-np.array(monthly_rmse_gpp_lb),
                                                  np.array(monthly_rmse_gpp_ub)-np.array(monthly_rmse_gpp)],
                    label=label, color=data_colours[i], capsize=5, marker='o')
    axs[1].errorbar(sample_periods_dt, monthly_rmse_le, yerr=[np.array(monthly_rmse_le)-np.array(monthly_rmse_le_lb),
                                                  np.array(monthly_rmse_le_ub)-np.array(monthly_rmse_le)],
                    label=label, color=data_colours[i], capsize=5, marker='o')

plt.subplots_adjust(hspace=0.0)
axs[0].set_ylabel('GPP RMSE (gC m$^{-2}$ s$^{-1}$)')
axs[1].set_ylabel('LE RMSE (W m$^{-2}$)')
axs[1].set_xlabel('')

plt.savefig("plots/Monthly_RMSE_time_series_normal_years.png")
plt.close()

# -- Plot monthly RMSE for each model --
print("Plotting monthly RMSE...")

months = np.arange(1, 13)
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for i, label in enumerate(labels):
    monthly_rmse_gpp = []
    monthly_rmse_gpp_lb = []
    monthly_rmse_gpp_ub = []

    monthly_rmse_le = []
    monthly_rmse_le_lb = []
    monthly_rmse_le_ub = []

    for month in months:
        monthly_data = Combined_data.sel(time=Combined_data['time.month'] == month)

        rmse_gpp, rmse_gpp_lb, rmse_gpp_ub = rmse_bootstrap(monthly_data["Diff_squared_GPP_" + label],
                                                            ci = confidence_interval,
                                                            n_resamples=bootstrap_resamples)
        rmse_le, rmse_le_lb, rmse_le_ub = rmse_bootstrap(monthly_data["Diff_squared_LE_" + label],
                                                         ci = confidence_interval,
                                                         n_resamples=bootstrap_resamples)

        monthly_rmse_gpp.append(rmse_gpp)
        monthly_rmse_gpp_lb.append(rmse_gpp_lb)
        monthly_rmse_gpp_ub.append(rmse_gpp_ub)

        monthly_rmse_le.append(rmse_le)
        monthly_rmse_le_lb.append(rmse_le_lb)
        monthly_rmse_le_ub.append(rmse_le_ub)

    axs[0].errorbar(months, monthly_rmse_gpp, yerr=[np.array(monthly_rmse_gpp)-np.array(monthly_rmse_gpp_lb),
                                                  np.array(monthly_rmse_gpp_ub)-np.array(monthly_rmse_gpp)],
                    label=label, color=data_colours[i], capsize=5, marker='o')
    axs[1].errorbar(months, monthly_rmse_le, yerr=[np.array(monthly_rmse_le)-np.array(monthly_rmse_le_lb),
                                                  np.array(monthly_rmse_le_ub)-np.array(monthly_rmse_le)],
                    label=label, color=data_colours[i], capsize=5, marker='o')

plt.subplots_adjust(hspace=0.0)
axs[0].set_ylabel('GPP RMSE (gC m$^{-2}$ s$^{-1}$)')
axs[1].set_ylabel('LE RMSE (W m$^{-2}$)')
axs[1].set_xlabel('Month')
axs[1].set_xticks(months)
axs[1].set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])

plt.savefig("plots/Monthly_RMSE_normal_years.png")
plt.close()

# -- Plot half hourly RMSE for each model --
print("Plotting half-hourly RMSE...")

half_hourly_times = pd.date_range(start="2000-01-01", end="2000-01-02", freq='30min')[:-1]
time_steps = np.arange(0, 48)
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for i, label in enumerate(labels):
    half_hourly_rmse_gpp = []
    half_hourly_rmse_gpp_lb = []
    half_hourly_rmse_gpp_ub = []

    half_hourly_rmse_le = []
    half_hourly_rmse_le_lb = []
    half_hourly_rmse_le_ub = []

    for time in half_hourly_times:
        half_hourly_data = Combined_data.sel(time=(Combined_data['time.hour'] == time.hour) &
                                            (Combined_data['time.minute'] == time.minute))

        rmse_gpp, rmse_gpp_lb, rmse_gpp_ub = rmse_bootstrap(half_hourly_data["Diff_squared_GPP_" + label],
                                                            ci = confidence_interval,
                                                            n_resamples=bootstrap_resamples)
        rmse_le, rmse_le_lb, rmse_le_ub = rmse_bootstrap(half_hourly_data["Diff_squared_LE_" + label],
                                                         ci = confidence_interval,
                                                         n_resamples=bootstrap_resamples)

        half_hourly_rmse_gpp.append(rmse_gpp)
        half_hourly_rmse_gpp_lb.append(rmse_gpp_lb)
        half_hourly_rmse_gpp_ub.append(rmse_gpp_ub)

        half_hourly_rmse_le.append(rmse_le)
        half_hourly_rmse_le_lb.append(rmse_le_lb)
        half_hourly_rmse_le_ub.append(rmse_le_ub)

    axs[0].errorbar(time_steps, half_hourly_rmse_gpp, yerr=[np.array(half_hourly_rmse_gpp)-np.array(half_hourly_rmse_gpp_lb),
                                                  np.array(half_hourly_rmse_gpp_ub)-np.array(half_hourly_rmse_gpp)],
                    label=label, color=data_colours[i], capsize=5, marker='o')
    axs[1].errorbar(time_steps, half_hourly_rmse_le, yerr=[np.array(half_hourly_rmse_le)-np.array(half_hourly_rmse_le_lb),
                                                  np.array(half_hourly_rmse_le_ub)-np.array(half_hourly_rmse_le)],
                    label=label, color=data_colours[i], capsize=5, marker='o')

plt.subplots_adjust(hspace=0.0)
axs[0].set_ylabel('GPP RMSE (gC m$^{-2}$ s$^{-1}$)')
axs[1].set_ylabel('LE RMSE (W m$^{-2}$)')
axs[1].set_xlabel('Time of day')

# Add tick every hour
axs[1].set_xticks(np.arange(0, 48, 2))
axs[1].set_xticklabels([f"{int(tick/2):02d}:{(tick%2)*30:02d}" for tick in np.arange(0, 48, 2)], rotation=45)

plt.savefig("plots/Half_hourly_RMSE_normal_years.png")
plt.close()