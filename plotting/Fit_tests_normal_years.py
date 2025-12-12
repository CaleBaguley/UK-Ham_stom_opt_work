import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import bootstrap
from xarray import open_dataset
import pandas as pd

import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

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

# Convert to xarray
observation_data = observation_data.set_index('time')
observation_data = observation_data.to_xarray()

# Reduce to period 2011 - 2018 (normal years)
observation_data = observation_data.sel(time=slice("2011-01-01", "2017-12-31"))

# Convert GPP units to umol m-2 s-1 to gC m-2 s-1
observation_data["GPP"] = observation_data["GPP"] * 1e-6 * 12.01

# -- Load the JULES output files --
print("Loading JULES output data...")
JULES_output_data = []

for file in JULES_output_files:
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

    JULES_output_data.append(current_array)

# calculate the yearly RMSE for GPP and LE
print("Calculating yearly RMSE for GPP and LE...")
rmse_results_yearly = []
for i in range(len(JULES_output_data)):
    print("  Calculating RMSE for:", labels[i])
    yearly_rmse = []
    for year in range(2011, 2018):
        # Select the data for the current year
        jules_year_data = JULES_output_data[i].sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
        obs_year_data = observation_data.sel(time=slice(jules_year_data.time.values[0], jules_year_data.time.values[-1]))

        # Calculate RMSE for GPP
        dif_vlaues_squared = (jules_year_data["GPP"].values - obs_year_data["GPP"].values)**2
        gpp_rmse = np.sqrt(np.mean(dif_vlaues_squared))

        # Bootstrap RMSE for GPP
        n_bootstrap = 1000
        bootstrap_rmse = []
        for _ in range(n_bootstrap):
            sample_indices = np.random.choice(len(dif_vlaues_squared), size=len(dif_vlaues_squared), replace=True)
            sample = dif_vlaues_squared[sample_indices]
            bootstrap_rmse.append(np.sqrt(np.mean(sample)))

        gpp_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

        # Calculate RMSE for LE
        dif_vlaues_squared = (jules_year_data["LE"].values - obs_year_data["LE"].values) ** 2
        le_rmse = np.sqrt(np.mean(dif_vlaues_squared))

        for _ in range(n_bootstrap):
            sample_indices = np.random.choice(len(dif_vlaues_squared), size=len(dif_vlaues_squared), replace=True)
            sample = dif_vlaues_squared[sample_indices]
            bootstrap_rmse.append(np.sqrt(np.mean(sample)))

        le_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

        # Bootstrap RMSE for GPP
        n_bootstrap = 1000
        bootstrap_rmse = []
        for _ in range(n_bootstrap):
            sample_indices = np.random.choice(len(dif_vlaues_squared), size=len(dif_vlaues_squared), replace=True)
            sample = dif_vlaues_squared[sample_indices]
            bootstrap_rmse.append(np.sqrt(np.mean(sample)))

        gpp_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

        yearly_rmse.append({"year": year,
                            "GPP_RMSE": gpp_rmse, "GPP_RMSE_error": gpp_rmse_error,
                            "LE_RMSE": le_rmse, "LE_RMSE_error": le_rmse_error})

    rmse_results_yearly.append({"label": labels[i], "yearly_rmse": yearly_rmse})

# Plot the RMSE results
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for i in range(len(rmse_results_yearly)):
    # Extract the yearly RMSE data
    years = [entry["year"] for entry in rmse_results_yearly[i]["yearly_rmse"]]
    years = pd.to_datetime(years, format='%Y')
    gpp_rmses = [entry["GPP_RMSE"] for entry in rmse_results_yearly[i]["yearly_rmse"]]
    gpp_rmses_errors = np.asarray([entry["GPP_RMSE_error"] for entry in rmse_results_yearly[i]["yearly_rmse"]]).T
    le_rmses = [entry["LE_RMSE"] for entry in rmse_results_yearly[i]["yearly_rmse"]]
    le_rmses_errors = np.asarray([entry["LE_RMSE_error"] for entry in rmse_results_yearly[i]["yearly_rmse"]]).T

    axs[0].errorbar(years, gpp_rmses, yerr = gpp_rmses_errors, lolims = True, uplims = True,
                    label=labels[i], color = data_colours[i])
    axs[1].errorbar(years, le_rmses, lolims = True, uplims = True,
                     yerr = le_rmses_errors, color = data_colours[i])

axs[0].set_ylabel("RMSE (GPP, gC m-2 s-1)")
axs[0].legend()
axs[1].set_ylabel("RMSE (LE, W m-2)")
axs[1].set_xlabel("Year")

plt.subplots_adjust(hspace=0)

plt.show()

# -- calculate the monthly timeseries RMSE for GPP and LE --
print("Calculating monthly RMSE for GPP and LE...")
rmse_results_monthly = []
for i in range(len(JULES_output_data)):
    print("  Calculating RMSE for:", labels[i])
    monthly_rmse = []
    for year in range(2011, 2018):
        for month in range(1, 13):
            # Select the data for the current month
            jules_month_data = JULES_output_data[i].sel(time=slice(f"{year}-{month:02d}", f"{year}-{month:02d}"))
            obs_month_data = observation_data.sel(time=slice(jules_month_data.time.values[0], jules_month_data.time.values[-1]))

            # Calculate RMSE for GPP
            gpp_rmse = np.sqrt(np.mean((jules_month_data["GPP"].values - obs_month_data["GPP"].values) ** 2))

            # Bootstrap RMSE for GPP
            n_bootstrap = 1000
            bootstrap_rmse = []
            dif_values_squared = (jules_month_data["GPP"].values - obs_month_data["GPP"].values) ** 2
            for _ in range(n_bootstrap):
                sample_indices = np.random.choice(len(dif_values_squared), size=len(dif_values_squared), replace=True)
                sample = dif_values_squared[sample_indices]
                bootstrap_rmse.append(np.sqrt(np.mean(sample)))

            gpp_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

            # Calculate RMSE for LE
            le_rmse = np.sqrt(np.mean((jules_month_data["LE"].values - obs_month_data["LE"].values) ** 2))

            # Bootstrap RMSE for LE
            bootstrap_rmse = []
            dif_values_squared = (jules_month_data["LE"].values - obs_month_data["LE"].values) ** 2
            for _ in range(n_bootstrap):
                sample_indices = np.random.choice(len(dif_values_squared), size=len(dif_values_squared), replace=True)
                sample = dif_values_squared[sample_indices]
                bootstrap_rmse.append(np.sqrt(np.mean(sample)))

            le_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

            monthly_rmse.append({"year": year, "month": month,
                                 "GPP_RMSE": gpp_rmse, "GPP_RMSE_error": gpp_rmse_error,
                                 "LE_RMSE": le_rmse, "LE_RMSE_error": le_rmse_error})

    rmse_results_monthly.append({"label": labels[i], "monthly_rmse": monthly_rmse})

# Plot the RMSE results
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for i in range(len(rmse_results_monthly)):
    # Extract the yearly RMSE data
    years = [entry["year"] for entry in rmse_results_monthly[i]["monthly_rmse"]]
    month = [entry["month"] for entry in rmse_results_monthly[i]["monthly_rmse"]]
    dates = [f"{years[j]}-{month[j]:02d}" for j in range(len(years))]
    dates = pd.to_datetime(dates)
    gpp_rmses = [entry["GPP_RMSE"] for entry in rmse_results_monthly[i]["monthly_rmse"]]
    gpp_rmses_errors = np.asarray([entry["GPP_RMSE_error"] for entry in rmse_results_monthly[i]["monthly_rmse"]]).T
    le_rmses = [entry["LE_RMSE"] for entry in rmse_results_monthly[i]["monthly_rmse"]]
    le_rmses_errors = np.asarray([entry["LE_RMSE_error"] for entry in rmse_results_monthly[i]["monthly_rmse"]]).T

    axs[0].errorbar(dates, gpp_rmses, yerr=gpp_rmses_errors, lolims=True, uplims=True,
                    label=labels[i], color=data_colours[i])
    axs[1].errorbar(dates, le_rmses, lolims=True, uplims=True,
                    yerr=le_rmses_errors, color=data_colours[i])

axs[0].set_ylabel("RMSE (GPP, gC m-2 s-1)")
axs[0].legend()
axs[1].set_ylabel("RMSE (LE, W m-2)")
axs[1].set_xlabel("Year")
axs[1].legend()

plt.subplots_adjust(hspace=0)

plt.show()

# Plot the RMSE for each month of the year combining all years
print("Calculating monthly (climatology) RMSE for GPP and LE...")
rmse_results_monthly_climatology = []
for i in range(len(JULES_output_data)):
    print("  Calculating RMSE for:", labels[i])
    monthly_rmse = []
    for month in range(1, 13):
        # Select the data for the current month across all years
        jules_month_data = JULES_output_data[i].sel(time=JULES_output_data[i].time.dt.month == month)
        obs_month_data = observation_data.sel(time=observation_data.time.dt.month == month)

        # Calculate RMSE for GPP
        dif_values_squared = (jules_month_data["GPP"].values - obs_month_data["GPP"].values) ** 2
        gpp_rmse = np.sqrt(np.mean(dif_values_squared))

        # Bootstrap RMSE for GPP
        n_bootstrap = 1000
        bootstrap_rmse = []

        for _ in range(n_bootstrap):
            sample_indices = np.random.choice(len(dif_values_squared), size=len(dif_values_squared), replace=True)
            sample = dif_values_squared[sample_indices]
            bootstrap_rmse.append(np.sqrt(np.mean(sample)))

        gpp_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

        # Calculate RMSE for LE
        le_rmse = np.sqrt(np.mean((jules_month_data["LE"].values -
                                   obs_month_data["LE"].values[:len(jules_month_data["LE"].values)]) ** 2))

        # Bootstrap RMSE for LE
        bootstrap_rmse = []
        dif_values_squared = (jules_month_data["LE"].values -
                              obs_month_data["LE"].values[:len(jules_month_data["LE"].values)]) ** 2
        for _ in range(n_bootstrap):
            sample_indices = np.random.choice(len(dif_values_squared), size=len(dif_values_squared), replace=True)
            sample = dif_values_squared[sample_indices]
            bootstrap_rmse.append(np.sqrt(np.mean(sample)))

        le_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

        monthly_rmse.append({"month": month,
                             "GPP_RMSE": gpp_rmse, "GPP_RMSE_error": gpp_rmse_error,
                             "LE_RMSE": le_rmse, "LE_RMSE_error": le_rmse_error})

    rmse_results_monthly_climatology.append({"label": labels[i], "monthly_rmse": monthly_rmse})
# Plot the RMSE results
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

months = np.datetime64('2000-01') + np.arange(12) * np.timedelta64(1, 'M')

for i in range(len(rmse_results_monthly_climatology)):
    # Extract the yearly RMSE data
    gpp_rmses = [entry["GPP_RMSE"] for entry in rmse_results_monthly_climatology[i]["monthly_rmse"]]
    gpp_rmses_errors = np.asarray([entry["GPP_RMSE_error"] for entry in rmse_results_monthly_climatology[i]["monthly_rmse"]]).T
    le_rmses = [entry["LE_RMSE"] for entry in rmse_results_monthly_climatology[i]["monthly_rmse"]]
    le_rmses_errors = np.asarray([entry["LE_RMSE_error"] for entry in rmse_results_monthly_climatology[i]["monthly_rmse"]]).T

    axs[0].errorbar(months, gpp_rmses, yerr=gpp_rmses_errors, lolims=True, uplims=True,
                    label=labels[i], color=data_colours[i])
    axs[1].errorbar(months, le_rmses, lolims=True, uplims=True,
                    yerr=le_rmses_errors, color=data_colours[i])

axs[0].set_ylabel("RMSE (GPP, gC m-2 s-1)")
axs[0].legend()
axs[1].set_ylabel("RMSE (LE, W m-2)")
axs[1].set_xlabel("Month")
axs[1].set_xticks(months)
axs[1].set_xticklabels([pd.to_datetime(m).strftime('%b') for m in months])
plt.subplots_adjust(hspace=0)
plt.show()

# -- calcualte the half-hourly RMSE for GPP and LE combining all days --
print("Calculating half-hourly RMSE for GPP and LE...")
rmse_results_half_hourly = []
for i in range(len(JULES_output_data)):
    print("  Calculating RMSE for:", labels[i])

    half_hourly_rmse = []
    for half_hour in range(48):
        # Select the data for the current half-hour across all days
        jules_half_hour_data = JULES_output_data[i].sel(time=JULES_output_data[i].time.dt.hour * 2 + JULES_output_data[i].time.dt.minute // 30 == half_hour)
        obs_half_hour_data = observation_data.sel(time=observation_data.time.dt.hour * 2 + observation_data.time.dt.minute // 30 == half_hour)

        print(jules_half_hour_data)
        print(obs_half_hour_data)

        # Calculate RMSE for GPP
        dif_values_squared = (jules_half_hour_data["GPP"].values
                              - obs_half_hour_data["GPP"].values[:len(jules_half_hour_data["GPP"].values)]) ** 2
        gpp_rmse = np.sqrt(np.mean(dif_values_squared))

        # Bootstrap RMSE for GPP
        n_bootstrap = 1000
        bootstrap_rmse = []

        for _ in range(n_bootstrap):
            sample_indices = np.random.choice(len(dif_values_squared), size=len(dif_values_squared), replace=True)
            sample = dif_values_squared[sample_indices]
            bootstrap_rmse.append(np.sqrt(np.mean(sample)))

        gpp_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

        # Calculate RMSE for LE
        le_rmse = np.sqrt(np.mean((jules_half_hour_data["LE"].values
                                   - obs_half_hour_data["LE"].values[:len(jules_half_hour_data["LE"].values)]) ** 2))

        # Bootstrap RMSE for LE
        bootstrap_rmse = []
        dif_values_squared = (jules_half_hour_data["LE"].values - obs_half_hour_data["LE"].values) ** 2
        for _ in range(n_bootstrap):
            sample_indices = np.random.choice(len(dif_values_squared), size=len(dif_values_squared), replace=True)
            sample = dif_values_squared[sample_indices]
            bootstrap_rmse.append(np.sqrt(np.mean(sample)))

        le_rmse_error = [np.percentile(bootstrap_rmse, 16.0), np.percentile(bootstrap_rmse, 84.0)]

        half_hourly_rmse.append({"half_hour": half_hour,
                                 "GPP_RMSE": gpp_rmse, "GPP_RMSE_error": gpp_rmse_error,
                                 "LE_RMSE": le_rmse, "LE_RMSE_error": le_rmse_error})

    rmse_results_half_hourly.append({"label": labels[i], "half_hourly_rmse": half_hourly_rmse})


# Plot the RMSE results
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for i in range(len(rmse_results_half_hourly)):
    axs[0].errorbar(i, rmse_results_half_hourly[i]["GPP_RMSE"],
                    yerr=np.asarray(rmse_results_half_hourly[i]["GPP_RMSE_error"]).reshape(2,1),
                    lolims=True, uplims=True,
                    label=rmse_results_half_hourly[i]["label"],
                    color=data_colours[i],
                    fmt='o')
    axs[1].errorbar(i, rmse_results_half_hourly[i]["LE_RMSE"],
                    yerr=np.asarray(rmse_results_half_hourly[i]["LE_RMSE_error"]).reshape(2,1),
                    lolims=True, uplims=True,
                    color=data_colours[i],
                    fmt='o')

axs[0].set_ylabel("RMSE (GPP, gC m-2 s-1)")
axs[0].set_xticks(range(len(rmse_results_half_hourly)))
axs[0].set_xticklabels([entry["label"] for entry in rmse_results_half_hourly])
axs[0].legend()
axs[1].set_ylabel("RMSE (LE, W m-2)")
axs[1].set_xticks(range(len(rmse_results_half_hourly)))
axs[1].set_xticklabels([entry["label"] for entry in rmse_results_half_hourly])
axs[1].set_xlabel("Model Run")
plt.subplots_adjust(hspace=0)
plt.show()
