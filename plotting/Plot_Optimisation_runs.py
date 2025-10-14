import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import os
import copy as cp

convert_units = True
fit_polynomial = False

kmax_range = [0.1e-9, 0.8e-9]
vsl_range = [17.44, 46.42]

vinit = 3.9
Nm = 0.01432
LMA = 10**2.16 / 1000


'''
# Optimisation run files
optimisation_run_files = ['../outputs/optimisation/Sperry_kmax_pft_optimisation_run_info.csv',
                          '../outputs/optimisation/Sperry_kmax_pft_optimisation_reduced_obs_run_info.csv',
                          '../outputs/optimisation/Sperry_kmax_pft_optimisation_spring_summer_daylight_run_info.csv',
                          '../outputs/optimisation/SOX_kmax_pft_optimisation_run_info.csv',
                          '../outputs/optimisation/SOX_kmax_pft_optimisation_reduced_obs_run_info.csv',
                          '../outputs/optimisation/SOX_kmax_pft_optimisation_spring_summer_daylight_run_info.csv'
                          ]

optimisation_run_labels = ['Sperry kmax optimisation',
                           'Sperry kmax optimisation spring summer',
                           'Sperry kmax optimisation spring summer daylight',
                           'SOX kmax optimisation',
                           'SOX kmax optimisation spring summer',
                           'SOX kmax optimisation spring summer daylight'
                           ]
'''

# Get optimisation run files
source_folder = '../outputs/optimisation/'
optimisation_run_files = []
optimisation_run_labels = []
optimisation_run_models = []
optimisation_run_optimised_variables = []

for file in os.listdir(source_folder):
    if file.endswith('run_info.csv'):
        optimisation_run_files.append(os.path.join(source_folder, file))

print(f"Found {len(optimisation_run_files)} optimisation run files")
for file in optimisation_run_files:
    print(f" - {file}")

# Get information from the file names

for file in optimisation_run_files:
    file = file.split('/')[-1]

    file_name_components = file.split('_')

    optimisation_run_models.append(cp.copy(file_name_components[0]))

    variable = file_name_components[1]
    i = 2
    while file_name_components[i] not in ['optimisation']:
        variable = variable + '_' + file_name_components[i]
        i += 1

    optimisation_run_optimised_variables.append(cp.copy(variable))

    label = optimisation_run_models[-1] + ' ' + optimisation_run_optimised_variables[-1] + ' optimisation'
    if 'spring_summer' in file:
        label = label + ', spring and summer only'
    elif 'summer' in file:
        label = label + ', summer only'
    if 'daylight' in file:
        label = label + ', daylight only'

    optimisation_run_labels.append(label)

# Load the optimisation run data
optimisation_run_data = []
for file in optimisation_run_files:
    current_array = pd.read_csv(file)
    optimisation_run_data.append(current_array)

# Extract weights from the column names
run_weights = []
run_variable_used = []
for i, run_data in enumerate(optimisation_run_data):
    # Extract weights from the column names
    current_run_weights = []
    current_run_variable_used = []
    for key in run_data.keys():
        if 'rmse' in key:
            weight = 1
            current_run_variable_used.append(True)
            if 'W=' in key:
                weight = key.split('=')[-1]
                weight = weight[:-1]
                weight = float(weight)
                if weight == 0:
                    weight = 1
                    current_run_variable_used[-1] = False

            current_run_weights.append(weight)
    run_weights.append(current_run_weights)
    run_variable_used.append(current_run_variable_used)

# Convert units
units = ['kg m-2 s-1', # GPP
         'W m-2', # LE
         'none'] # combined RMSE
if convert_units:

    # Convert kmax_pft_io from mol m-2 s-1 Pa-1 to mmol m-2 s-1 MPa-1
    kmax_scale = 1e6 * 1e3
    kmax_range = [val * kmax_scale for val in kmax_range]

    for i, run_data in enumerate(optimisation_run_data):

        if 'kmax_pft' == optimisation_run_optimised_variables[i]:
            # Convert kmax_pft_io from mol m-2 s-1 Pa-1 to mmol m-2 s-1 MPa-1
            run_data[optimisation_run_optimised_variables[i] + '_io'] =\
                run_data[optimisation_run_optimised_variables[i] + '_io'] * kmax_scale
        elif 'vsl' == optimisation_run_optimised_variables[i]:
            run_data[optimisation_run_optimised_variables[i] + '_io'] = \
                vinit + run_data[optimisation_run_optimised_variables[i] + '_io'] * Nm * LMA * 1000

        # Convert GPP from kg m-2 s-1 to g m-2 day-1
        run_weight_index = 0
        for j, key in enumerate(run_data.keys()):
            if 'rmse_GPP' in key:
                # Scale the data
                GPP_scale = 1000 * 86400
                run_data[key] = run_data[key] * GPP_scale
                run_weights[i][run_weight_index] = run_weights[i][run_weight_index] / GPP_scale
                break

            if 'rmse' in key:
                run_weight_index += 1

    units = ['g m-2 day-1',  # GPP
             'W m-2',  # LE
             'none']  # combined RMSE

# Plot the optimisation run data
for i, run_data in enumerate(optimisation_run_data):
    # grab all rmse values
    rmse_col_keys = []
    for key in run_data.keys():
        if 'rmse' in key:
            rmse_col_keys.append(key)

    # drop any rows with NaN values
    run_data = run_data.dropna()

    fig, axs = plt.subplots(len(rmse_col_keys), 1, figsize=(10, 8), sharex=True)

    for j, key in enumerate(rmse_col_keys):
        axs[j].scatter(run_data[optimisation_run_optimised_variables[i] + '_io'], run_data[key] * run_weights[i][j], zorder = 2)
        if run_variable_used[i][j] == False:
            axs[j].set_ylabel(f'{key.split(" ")[0]}\n(not used in optimisation)')
        else:
            axs[j].set_ylabel(f'{key.split(" ")[0]} * {run_weights[i][j]:.2g}')
        axs[j].set_ylim(0.99*min(run_data[key] * run_weights[i][j]), 1.01*max(run_data[key] * run_weights[i][j]))
        axs[j].yaxis.set_major_formatter(mtick.FormatStrFormatter('%.2e'))

        # Add non-scaled RMSE values to the plot
        if j != len(rmse_col_keys) - 1:
            twin_axs = axs[j].twinx()
            y_lims = axs[j].get_ylim()
            y_lims = (y_lims[0]/run_weights[i][j], y_lims[1]/run_weights[i][j])
            twin_axs.set_ylim(y_lims)
            twin_axs.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.2e'))
            twin_axs.set_ylabel(f'{key.split(" ")[0]} ({units[j]})')

        # Find the minimum of the data
        min_index = run_data[key].idxmin()
        min_kmax = run_data[optimisation_run_optimised_variables[i] + '_io'][min_index]

        # Plot the minimum
        axs[j].axvline(x=min_kmax, color='blue', linestyle='--', label = f'Minimum: {min_kmax:.2e}')

        if(fit_polynomial):
            # Fit polynomial to find minimum
            poly_fit_out = np.polyfit(run_data['kmax_pft_io'],
                                      run_data[rmse_col_keys[j]] * run_weights[i][j],
                                      2,
                                      full = True,
                                      cov = False)

            polynomial = poly_fit_out[0]
            residuals = poly_fit_out[1]

            print(f'Polynomial for {key}: {polynomial}')
            print(f'Residuals for {key}: {residuals}')

            # Plot polynomial
            x_lim = axs[j].get_xlim()
            x = np.linspace(x_lim[0], x_lim[1], 100)
            y = polynomial[0] * x**2 + polynomial[1] * x + polynomial[2]
            axs[j].plot(x, y, zorder = 1, color = 'black', linestyle = '--')

            # Calculate minimum of polynomial
            x_min = -polynomial[1] / (2 * polynomial[0])
            axs[j].axvline(x=x_min, color='black', linestyle='--', label = f'Poly Min: {x_min:.2e}')

            # Reset x-axis limits
            axs[j].set_xlim(x_lim)

        axs[j].legend(loc='upper right')

    # Format the plot
    #axs[0].set_xlim(kmax_range)
    if optimisation_run_optimised_variables[i] == 'kmax_pft':
        axs[-1].set_xlabel('kmax_pft_io (mmol m-2 s-1 MPa-1)')
    elif optimisation_run_optimised_variables[i] == 'vsl':
        axs[-1].set_xlabel('Vcmax')
    else:
        axs[-1].set_xlabel(optimisation_run_optimised_variables[i])

    axs[0].set_title(optimisation_run_labels[i])
    plt.subplots_adjust(hspace=0.)
    plt.savefig(f'plots/optimisation/{optimisation_run_labels[i].replace(" ", "_").replace(",","")}.png')
    plt.close()

