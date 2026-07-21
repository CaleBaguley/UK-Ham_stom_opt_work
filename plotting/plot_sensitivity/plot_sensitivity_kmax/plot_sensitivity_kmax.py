import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -- Parameters --

# Source file
source_file = '../../../outputs/sensitivity_kmax/latest_run/output_sensitivity_kmax_weight.csv'

# Parameter values when held constant
leaf_weight_default = 0.4
kmax_weight_default = 0.05
k_threshold_default = 0.01

# -- Setup --
# Load data from file
sensitivity_data = pd.read_csv(source_file)

print(sensitivity_data)

# Get input parameter values
leaf_weight = np.unique(sensitivity_data[' leaf_weight'].values)
kmax_weight = np.unique(sensitivity_data[' kmax_weight'].values)
k_threshold = np.unique(sensitivity_data[' k_threshold'].values)

print("leaf_weight values: ")
print(leaf_weight)
print("kmax_weight values: ")
print(kmax_weight)
print('k_threshold values: ')
print(k_threshold)

# Reshape PLC array to 2d
Max_PLC_array = sensitivity_data[' maximum PLC (%)'].values
Max_PLC_array = Max_PLC_array.reshape([len(leaf_weight), len(kmax_weight), len(k_threshold)])

Final_PLC_array = sensitivity_data[' maximum PLC (%)'].values
Final_PLC_array = Max_PLC_array.reshape([len(leaf_weight), len(kmax_weight), len(k_threshold)])

def plot_PLC_over_weaights(PLC_array,
                           leaf_weight,
                           kmax_weight,
                           k_threshold,
                           default_values,
                           ylabel,
                           file_prefix):

    # Identify index closest to default values
    leaf_weight_default_index = min(range(len(leaf_weight)), key=lambda i: abs(leaf_weight[i] - default_values[0]))
    kmax_weight_default_index = min(range(len(kmax_weight)), key=lambda i: abs(kmax_weight[i] - default_values[1]))
    k_threshold_default_index = min(range(len(k_threshold)), key=lambda i: abs(k_threshold[i] - default_values[2]))

    print('Default values used:')
    print(f'leaf weight: {leaf_weight[leaf_weight_default_index]}')
    print(f'kamx weight: {kmax_weight[kmax_weight_default_index]}')
    print(f'k threshold: {k_threshold[k_threshold_default_index]}')

    # -- Get maximum and minimum values across each axis --
    leaf_weight_max = np.max(PLC_array, axis = (1, 2))
    leaf_weight_min = np.min(PLC_array, axis = (1, 2))
    leaf_weight_plus_std  = np.percentile(PLC_array, 84, axis = (1, 2))
    leaf_weight_median    = np.percentile(PLC_array, 50, axis = (1, 2))
    leaf_weight_minus_std = np.percentile(PLC_array, 16, axis = (1, 2))

    kmax_weight_max = np.max(PLC_array, axis = (0, 2))
    kmax_weight_min = np.min(PLC_array, axis = (0, 2))
    kmax_weight_plus_std  = np.percentile(PLC_array, 84, axis = (0, 2))
    kmax_weight_median    = np.percentile(PLC_array, 50, axis = (0, 2))
    kmax_weight_minus_std = np.percentile(PLC_array, 16, axis = (0, 2))

    k_threshold_max = np.max(PLC_array, axis = (0, 1))
    k_threshold_min = np.min(PLC_array, axis = (0, 1))
    k_threshold_plus_std  = np.percentile(PLC_array, 84, axis = (0, 1))
    k_threshold_median    = np.percentile(PLC_array, 50, axis = (0, 1))
    k_threshold_minus_std = np.percentile(PLC_array, 16, axis = (0, 1))

    # -- Plot --

    # Plot PLC as a function of leaf weight
    plt.plot(leaf_weight, leaf_weight_median, c = 'black')
    plt.fill_between(leaf_weight, leaf_weight_plus_std, leaf_weight_minus_std, color = None, facecolor = 'lightgrey')
    plt.plot(leaf_weight, leaf_weight_min, c = 'grey', linestyle = ':')
    plt.plot(leaf_weight, leaf_weight_max, c = 'grey', linestyle = ':')

    plt.plot(leaf_weight, PLC_array[:, kmax_weight_default_index, k_threshold_default_index], c ='blue')
    plt.scatter(leaf_weight[leaf_weight_default_index],
                PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index])

    #plt.legend()
    plt.xlabel('Leaf conductance weight')
    plt.ylabel(ylabel)
    plt.savefig('../../plots/sensitivity/'+file_prefix+'Leaf_conductance_weight.png')
    plt.close()

    # Plot PLC as a function of leaf weight
    plt.plot(kmax_weight, kmax_weight_median, c = 'black')
    plt.fill_between(kmax_weight, kmax_weight_plus_std, kmax_weight_minus_std, color = None, facecolor = 'lightgrey')
    plt.plot(kmax_weight, kmax_weight_min, c = 'grey', linestyle = ':')
    plt.plot(kmax_weight, kmax_weight_max, c = 'grey', linestyle = ':')

    plt.plot(kmax_weight, PLC_array[leaf_weight_default_index, :, k_threshold_default_index], c ='blue')
    plt.scatter(kmax_weight[kmax_weight_default_index],
                PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index])

    #plt.legend()
    plt.xlabel('New Kmax weight')
    plt.ylabel(ylabel)
    plt.savefig('../../plots/sensitivity/'+file_prefix+'New_Kmax_weight.png')
    plt.close()

    # Plot PLC as a function of conductance threshold
    plt.plot(k_threshold, k_threshold_median, c = 'black')
    plt.fill_between(k_threshold, k_threshold_plus_std, k_threshold_minus_std, color = None, facecolor = 'lightgrey')
    plt.plot(k_threshold, k_threshold_min, c = 'grey', linestyle = ':')
    plt.plot(k_threshold, k_threshold_max, c = 'grey', linestyle = ':')

    plt.plot(k_threshold, PLC_array[leaf_weight_default_index, kmax_weight_default_index, :], c ='blue')
    plt.scatter(k_threshold[k_threshold_default_index],
                PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index])

    #plt.legend()
    plt.xlabel('Conductance change threshold ($mol m^{-2} s^{-1} Pa^{-1}$)')
    plt.ylabel(ylabel)
    plt.savefig('../../plots/sensitivity/'+file_prefix+'k_threshold.png')
    plt.close()

plot_PLC_over_weaights(Max_PLC_array,
                       leaf_weight,
                       kmax_weight,
                       k_threshold,
                       [leaf_weight_default, kmax_weight_default, k_threshold_default],
                       'Maximum percentage loss of conductance during 2022 (%)',
                       'max_PLC_')

plot_PLC_over_weaights(Final_PLC_array,
                       leaf_weight,
                       kmax_weight,
                       k_threshold,
                       [leaf_weight_default, kmax_weight_default, k_threshold_default],
                       'Percentage loss of conductance post 2022 (%)',
                       'final_PLC_')

# -- Identify weights for median PLC --
# First get the median
median_of_Max_PLC = np.percentile(Max_PLC_array, 50)
median_of_final_PLC = np.percentile(Final_PLC_array, 50)

# Find the associated indices
indices_of_median_of_Max_PLC = np.where(Max_PLC_array == median_of_Max_PLC)
indices_of_median_of_final_PLC = np.where(Final_PLC_array == median_of_final_PLC)

# Print out the asociated weighting values
