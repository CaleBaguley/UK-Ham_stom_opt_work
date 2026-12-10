
from xarray import open_dataset, concat
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import inspect
import pandas as pd
import matplotlib.dates as mdates


currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
from input_handeling import run_input_handeling

# -- Input variables --
calculate_percentage_differences = False

# Stress indicators
stress_indicator = ["beta",
                    "wp",
                    "wp",
                    "wp",
                    "wp",
                    "wp"]

# Keys
gpp_key = "GPP"
latent_heat_key = "Qle"
beta_key = "fsmc"
psi_root_key = "psi_root_zone_pft"
psi_leaf_key = "psi_leaf_pft"
PLC_key = "PLC_pft"

# Plot settings
smoothing_window = 4

lower_percentile = 0.16
upper_percentile = 0.84

years_plotted = 3

# Plot formatting options
figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 20}
tick_text  = {'labelsize': 20}

line_width = 3

bootstrap_samples = 1000

# -- Source files --
# Handle input arguments
# Set up the file address for the post 2022 run files
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv,
                                                               default_files=
                                                               [
    "../../outputs/increasing_drought_intensity_outputs/with_preceding_year/Base_JULES/",
    "../../outputs/increasing_drought_intensity_outputs/with_preceding_year/stom_opt_profit_max/"],
                                                               default_labels= ["CTRL", "Profit-Max"],
                                                               SOX_files=
                                                               [
    "../../outputs/increasing_drought_intensity_outputs/with_preceding_year/stom_opt_sox/"],
                                                               SOX_labels= ["SOX"],
                                                               impairment_files=
                                                               [
    "../../outputs/increasing_drought_intensity_outputs/with_preceding_year/impairment_kmax/",
    "../../outputs/increasing_drought_intensity_outputs/with_preceding_year/impairment_whole_trunk/"],
                                                               impairment_labels= ["$K_{max}$-\nimpaired", "Trunk-\nimpaired"],
                                                               experimental_file=
    ["../../outputs/increasing_drought_intensity_outputs/with_preceding_year/experimental_run/"],
                                                               experimental_label= ["Experimental"])

labels_single_line = [label.replace('\n', ' ') for label in labels]

# Observation files
observation_file_2022 = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_2022.csv"

# Flag if beta indicator is used
uses_beta_indicator = any([indicator == 'beta' for indicator in stress_indicator])

# -- Load the JULES output files --
print("-- Load the JULES output files --")
JULES_output_data = []
JULES_output_file = []
JULES_output_year = []

for folder in JULES_output_files:

    # Get the list of files in the folder
    current_files = [f for f in os.listdir(folder) if f.endswith(".nc")]
    current_output_data = []
    current_output_years = []

    for file in current_files:
        print(f"  Loading file: {file}")

        # Load data file
        current = open_dataset(folder + file)
        current = current.sel(time=slice(np.datetime64("2022-01-01"), np.datetime64(f"{2022 + years_plotted}-01-01")))
        current_output_data.append(deepcopy(current))
        current_output_years.append(int(file.split("_")[-1].split(".")[0]))
        print(f"    Year: {current_output_years[-1]}")
        print(f"    Data range: {current_output_data[-1].time.values[0]} to {current_output_data[-1].time.values[-1]}")

    # Save the data for this model run
    JULES_output_data.append(deepcopy(current_output_data))
    JULES_output_year.append(deepcopy(current_output_years))


# -- Load the observation data --
print("-- Load the observation data --")

observation_data_2022 = pd.read_csv(observation_file_2022)

observation_data_2022 = observation_data_2022.rename(columns={"time": "DateTime"})

# Reduce to key observation data
observation_data_2022 = observation_data_2022[["DateTime", "LE"]]

# Convert the date to a datetime object
observation_data_2022['time'] = pd.to_datetime(observation_data_2022['DateTime'])

# Convert to xarray
observation_data_2022 = observation_data_2022.set_index('time')
observation_data_2022 = observation_data_2022.to_xarray()

# -- Clean the data --
print("-- Clean the data --")
for i in range(len(JULES_output_data)):
    # Reduce to the variables of interest
    if stress_indicator[i] == 'beta':
        for j in range(len(JULES_output_data[i])):
            JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key, latent_heat_key, beta_key]]
    elif stress_indicator[i] == 'wp':
        for j in range(len(JULES_output_data[i])):
            JULES_output_data[i][j] = JULES_output_data[i][j][[gpp_key, latent_heat_key, psi_root_key, psi_leaf_key, PLC_key]]
    else:
        raise ValueError(f"The input stress for indicator run set {i} must be either 'beta' or 'wp'.")

    for j in range(len(JULES_output_data[i])):
        # Remove x and y coordinates
        JULES_output_data[i][j] = JULES_output_data[i][j].squeeze(['x','y'])

        # Remove latitude and longitude coordinates
        JULES_output_data[i][j] = JULES_output_data[i][j].drop_vars(["latitude", "longitude"])

        # Select pft 0
        JULES_output_data[i][j] = JULES_output_data[i][j].isel(pft=0)

# -- Convert to daily values --
print("-- Convert to daily values --")
# Run data
for i in range(len(JULES_output_data)):
    for j in range(len(JULES_output_data[i])):
        # Convert PLC to daily max
        # Make a separate version of this to override the mean calculation.
        if(stress_indicator[i] == 'wp'):
            tmp_plc_daily_max = JULES_output_data[i][j][PLC_key].resample(time="1D").max()

        # Convert GPP from kgC m-2 s-1 to gC m-2 timestep-1
        # kgC -> gC: * 1000
        # s-1 -> timestep-1: * timestep
        timestep = JULES_output_data[i][j]["time"].values[1] - JULES_output_data[i][j]["time"].values[0]
        timestep = timestep.astype("timedelta64[s]").astype(int)
        JULES_output_data[i][j][gpp_key] = JULES_output_data[i][j][gpp_key] * 1000 * timestep

        # Convert to daily mean
        JULES_output_data[i][j] = JULES_output_data[i][j].resample(time="1D").mean()

        # Convert GPP to daily total
        steps_per_day = np.timedelta64(1, 'D').astype('timedelta64[s]').astype(int) / timestep
        JULES_output_data[i][j][gpp_key] = JULES_output_data[i][j][gpp_key] * steps_per_day

        # Convert PLC to daily max
        if(stress_indicator[i] == 'wp'):
            # Add the PLC to the dataset
            JULES_output_data[i][j][PLC_key] = tmp_plc_daily_max

# observation data
# Convert to daily mean
observation_data_2022 = observation_data_2022.resample(time="1D").mean()

# -- Combine data by preceding average year --
print("-- Combine data --")
JULES_output_data_combined = []
for i in range(len(JULES_output_data)):
    print(f"{i} of {len(JULES_output_data)}")
    # Setup variable to hold the combined data
    current_data_set = JULES_output_data[i][0]

    # Add and set value for the run year dimension
    current_data_set = current_data_set.assign_coords({'run_year':JULES_output_year[i][0]})

    for j in range(1, len(JULES_output_data[i])):
        tmp_data_set = JULES_output_data[i][j].assign_coords({'run_year':JULES_output_year[i][j]})

        current_data_set = concat([current_data_set, tmp_data_set], dim='run_year')

    JULES_output_data_combined.append(deepcopy(current_data_set))

# -- Smooth the data --
print("-- Smooth the data --")
for i in range(len(JULES_output_data_combined)):
    for key in JULES_output_data_combined[i].keys():
        JULES_output_data_combined[i][key] = (JULES_output_data_combined[i][key].rolling(time=smoothing_window,
                                                                                         center=True,
                                                                                         min_periods=1).mean())

observation_data_2022 = (observation_data_2022.rolling(time=smoothing_window,
                                                       center=True,
                                                       min_periods=1).mean())

# -- Calcualte peak PLC for each run amd year --
print("-- Calcualte peak PLC for each run --")
for i in range(len(JULES_output_data)):
    if stress_indicator[i] == 'wp':
        print(f"Peak PLC for {labels_single_line[i]}:")
        for year in range(2022, 2022 + years_plotted):
            start_date = np.datetime64(f"{year}-01-01")
            end_date   = np.datetime64(f"{year}-12-31")

            yearly_data = JULES_output_data_combined[i].sel(time=slice(start_date, end_date))
            peak_plc = yearly_data[PLC_key].max().values

            # Calculate 16th and 84th percentiles
            lower_bound_plc = np.percentile(peak_plc, 16)
            median_plc = np.percentile(peak_plc, 50)
            upper_bound_plc = np.percentile(peak_plc, 84)

            print(f"{year}: {median_plc:.2f} %, pm: +{upper_bound_plc - peak_plc:.2f}, -{peak_plc - lower_bound_plc:.2f}")
        print("")

# -- Plot the data --
print("-- Plot the data --")
fig, axs = plt.subplots(3, figsize=figsize, sharex=True)

for i in range(len(JULES_output_data_combined)):

    # Plot the GPP
    axs[0].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[gpp_key].values,
             label=labels[i], color=data_colours[i])

    axs[0].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[gpp_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[gpp_key].values,
                        alpha=0.3, color=data_colours[i])

    # Plot the latent heat
    axs[1].plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[latent_heat_key].values,
             label=labels[i], color=data_colours[i])

    axs[1].fill_between(JULES_output_data_combined[i].time.values,
                        JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[latent_heat_key].values,
                        JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[latent_heat_key].values,
                        alpha=0.3, color=data_colours[i])

    # Plot water potentials
    if stress_indicator[i] == 'wp':
        # plot root water potential
        axs[2].plot(JULES_output_data_combined[i].time.values,
                    JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_root_key].values,
                    label=labels[i], color=data_colours[i], linestyle=':')

        axs[2].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[psi_root_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[psi_root_key].values,
                            alpha=0.3, color=data_colours[i])

        axs[2].plot(JULES_output_data_combined[i].time.values,
                 JULES_output_data_combined[i].quantile(0.5, dim='run_year')[psi_leaf_key].values,
                 label=labels[i], color=data_colours[i])

        axs[2].fill_between(JULES_output_data_combined[i].time.values,
                            JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[psi_leaf_key].values,
                            JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[psi_leaf_key].values,
                            alpha=0.3, color=data_colours[i])

    elif stress_indicator[i] == 'beta':
        # plot beta stress indicator as second y-axis
        ax2 = axs[2].twinx()
        ax2.plot(JULES_output_data_combined[i].time.values,
                 JULES_output_data_combined[i].quantile(0.5, dim='run_year')[beta_key].values,
                 label=labels[i], color=data_colours[i])

# Format the plot
# Set x range
axs[0].set_xlim([np.datetime64("2022-01-01"), np.datetime64(f"{2022 + years_plotted}-01-01")])

# Set y range
#axs[2].set_ylim([-2.5, 0.1])

# Remove hspace
plt.subplots_adjust(hspace=0.0)

# Set labels
axs[2].set_xlabel("Time")
# Set y-axis labels
axs[0].set_ylabel('GPP\n($gC m^{-2} d^{-1}$)', **axis_txt)
axs[1].set_ylabel('Latent heat\n($W m^{-2}$)', **axis_txt)
axs[2].set_ylabel('Water potential\n($MPa$)', **axis_txt)

# Set beta y-axis label
if uses_beta_indicator:
    ax2.set_ylabel('$\\theta$ ($-$)', **axis_txt)

'''# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(len(JULES_output_data)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

# Add the observation lines to the legend
legend_labels.append(f"Obs")
legend_lines.append(plt.Line2D([0], [0], color="black", lw=2, alpha=0.3))

legend = axs[0].legend(legend_lines, legend_labels, ncol=1, loc="upper left", frameon = False,
                       **legend_txt, bbox_to_anchor=(0.995,0.99))'''

# Set the x ticks to only show month
axs[2].xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs[2].xaxis.get_major_locator()))
current_x_ticks_labels = axs[2].get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs[2].set_xticklabels(current_x_ticks_labels, **axis_txt)

# set the x-axis label
axs[2].set_xlabel('')
text_instances = []
text_instances.append(plt.text(0.17, -0.21, '2022',
                               ha='center', va='top', transform=axs[2].transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.50, -0.21, 'Half rainfall',
                               ha='center', va='top', transform=axs[2].transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.83, -0.21, 'Quarter rainfall',
                               ha='center', va='top', transform=axs[2].transAxes, **axis_txt)
                      )

# Set the tick parameters
axs[0].tick_params(**tick_text)
axs[1].tick_params(**tick_text)
axs[2].tick_params(**tick_text)
if uses_beta_indicator:
    ax2.tick_params(**tick_text)

# Adjust the margins
plt.subplots_adjust(left = 0.10, right=0.90, top=0.90, bottom=0.15)

# Add subfigure labels
axs[0].text(0.005, 0.87, '(a)', transform=axs[0].transAxes, **axis_txt)
axs[1].text(0.005, 0.87, '(b)', transform=axs[1].transAxes, **axis_txt)
axs[2].text(0.005, 0.65, '(c)', transform=axs[2].transAxes, **axis_txt)

# -- Save the plot --
output_address = "../plots/increasing_drought_intensity/Increasing_drought_flux_results_with_lead_in_year.png"
print(f"Saving to {output_address}")
plt.savefig(output_address)
plt.close()

# -- Plot the PLC in a separate figure --
print("-- Plot the PLC in a separate figure --")
inch = 2.54
fig, axs = plt.subplots(figsize=(43/inch, 20/inch))
for i in range(len(JULES_output_data)):

    if stress_indicator[i] != 'wp':
        continue

    # Plot PLC
    axs.plot(JULES_output_data_combined[i].time.values,
             JULES_output_data_combined[i].quantile(0.5, dim='run_year')[PLC_key].values,
             label=labels[i], color=data_colours[i], linewidth=line_width)

    axs.fill_between(JULES_output_data_combined[i].time.values,
                     JULES_output_data_combined[i].quantile(lower_percentile, dim='run_year')[PLC_key].values,
                     JULES_output_data_combined[i].quantile(upper_percentile, dim='run_year')[PLC_key].values,
                     alpha=0.3, color=data_colours[i])

# Format the plot

# Set x range
axs.set_xlim([np.datetime64("2022-01-01"), np.datetime64(f"{2022 + years_plotted}-01-01")])

axs.xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs.xaxis.get_major_locator()))
current_x_ticks_labels = axs.get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs.set_xticklabels(current_x_ticks_labels, **axis_txt)

# set the x-axis label
axs.set_xlabel('')
text_instances = []
text_instances.append(plt.text(0.17, -0.1, '2022',
                               ha='center', va='top', transform=axs.transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.50, -0.1, 'Half rainfall',
                               ha='center', va='top', transform=axs.transAxes, **axis_txt)
                      )
text_instances.append(plt.text(0.83, -0.1, 'Quarter rainfall',
                               ha='center', va='top', transform=axs.transAxes, **axis_txt)
                      )


# Set y range
#axs.set_ylim([0.0, 55.0])

# Set the y-axis label
axs.set_ylabel('PLC (%)', **axis_txt)

# Set the tick parameters
axs.tick_params(**tick_text)

# Adjust the margins
plt.subplots_adjust(left = 0.10, right=0.95, top=0.85, bottom=0.15)

# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(1, len(labels)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=line_width))

'''legend = axs.legend(legend_lines, legend_labels, ncol=len(legend_labels), loc="upper left", frameon = False,
                    **legend_txt, bbox_to_anchor=(0.0, 1.2))'''

output_address = "../plots/increasing_drought_intensity/PLC_results_with_lead_in_year.png"
print(f"Saving to {output_address}")
plt.savefig(output_address)

# Set x range
axs.set_xlim([np.datetime64("2022-01-01"), np.datetime64(f"2023-01-01")])

axs.xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(axs.xaxis.get_major_locator()))
current_x_ticks_labels = axs.get_xticklabels()
for i in range(len(current_x_ticks_labels)):
    if current_x_ticks_labels[i].get_text().isnumeric():
        current_x_ticks_labels[i].set_text('Jan')  # Get only the month
axs.set_xticklabels(current_x_ticks_labels, **axis_txt)

# set the x-axis label
axs.set_xlabel('')
text_instances = []
text_instances.append(plt.text(0.50, -0.21, '2022',
                               ha='center', va='top', transform=axs.transAxes, **axis_txt)
                      )


# Set y range
axs.set_ylim([0.0, 25.0])

# Set the y-axis label
axs.set_ylabel('PLC (%)', **axis_txt)

# Set the tick parameters
axs.tick_params(**tick_text)

# Adjust the margins
plt.subplots_adjust(left = 0.10, right=0.95, top=0.95, bottom=0.15)

# Set legend
# Add a legend to the plots
legend_labels = []
legend_lines = []

# Add the data lines to the legend
for i in range(1, len(labels)):
    legend_labels.append(labels[i])
    legend_lines.append(plt.Line2D([0], [0], color=data_colours[i], lw=2))

legend = axs.legend(legend_lines, legend_labels, ncol=1, loc="upper left", frameon = False,
                    **legend_txt, bbox_to_anchor=(0.00, 0.999))

plt.savefig("../plots/increasing_drought_intensity/PLC_results_2022_with_lead_in_year.png")


plt.close()