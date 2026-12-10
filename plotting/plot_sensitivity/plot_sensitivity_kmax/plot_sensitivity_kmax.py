import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -- Parameters --

figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 18}
tick_text  = {'labelsize': 18}

# Source file
source_file = '../../../outputs/sensitivity_kmax/latest_run/output_sensitivity_kmax_weight.csv'
#source_file = '../../../outputs/sensitivity_kmax/latest_run/output_sensitivity_kmax_weight_0-1_0-0.2_0-0.2.csv'

# Parameter values when held constant
leaf_weight_default = 0.5
kmax_weight_default = 0.04
k_threshold_default = 0.04
"""leaf_weight_default = 0.3
kmax_weight_default = 0.07
k_threshold_default = 0.03"""

# -- Setup --
# Load data from file
sensitivity_data = pd.read_csv(source_file)

# Reduce weights to range
#sensitivity_data = sensitivity_data.loc[sensitivity_data[' kmax_weight'] <= 0.1]
#sensitivity_data = sensitivity_data.loc[sensitivity_data[' kmax_weight'] > 0.0]
sensitivity_data = sensitivity_data.loc[sensitivity_data[' k_threshold'] <= 0.1]

# Get input parameter values
leaf_weight = np.unique(sensitivity_data[' leaf_weight'].values)
kmax_weight = np.unique(sensitivity_data[' kmax_weight'].values)
k_threshold = np.unique(sensitivity_data[' k_threshold'].values)

# Reshape PLC array to 3d
Max_PLC_array = sensitivity_data[' maximum PLC (%)'].values
Max_PLC_array = Max_PLC_array.reshape([len(leaf_weight), len(kmax_weight), len(k_threshold)])

Final_PLC_array = sensitivity_data[' final PLC (%)'].values
Final_PLC_array = Final_PLC_array.reshape([len(leaf_weight), len(kmax_weight), len(k_threshold)])

Runtime = sensitivity_data[' run_time (s)'].values
Runtime = Runtime.reshape([len(leaf_weight), len(kmax_weight), len(k_threshold)])

anomaly_index_lw, anomaly_index_kw, anomaly_index_kt = np.where(Final_PLC_array > 100)
print("Anomalous final PLC")
for i in range(len(anomaly_index_lw)):
    print(f"({leaf_weight[anomaly_index_lw[i]]:2.2}, {kmax_weight[anomaly_index_kw[i]]:2.2}, {k_threshold[anomaly_index_kt[i]]:2.2})" +
          f" = {Final_PLC_array[anomaly_index_lw[i], anomaly_index_kw[i], anomaly_index_kt[i]]:2.2}%" +
          f" run time = {Runtime[anomaly_index_lw[i], anomaly_index_kw[i], anomaly_index_kt[i]]:2.2} (s)")

print(f"average run time = {np.mean(Runtime)} (s)")

if(True):
    for i in range(len(sensitivity_data)):
        print(f"Run {sensitivity_data['run_id'].values[i]}: " +
              f"{sensitivity_data[' leaf_weight'].values[i]:.1}, " +
              f"{sensitivity_data[' kmax_weight'].values[i]:.1}, " +
              f"{sensitivity_data[' k_threshold'].values[i]:.1}, " +
              f"{sensitivity_data[' maximum PLC (%)'].values[i]:.3}, " +
              f"{sensitivity_data[' final PLC (%)'].values[i]:.3}")

print("Variable ranges:")
print(f"leaf weight: {leaf_weight[0]:.2} - {leaf_weight[-1]:.2}")
print(f"kmax weight: {kmax_weight[0]:.2} - {kmax_weight[-1]:.2}")
print(f"k threshold: {k_threshold[0]:.2} - {k_threshold[-1]:.2}\n")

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

    print(f"Default parameter result: {PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index]}")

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
    """plt.plot(leaf_weight, leaf_weight_min, c = 'grey', linestyle = ':')
    plt.plot(leaf_weight, leaf_weight_max, c = 'grey', linestyle = ':')"""

    plt.plot(leaf_weight, PLC_array[:, kmax_weight_default_index, k_threshold_default_index], c ='blue')
    plt.scatter(leaf_weight[leaf_weight_default_index],
                PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index])

    #plt.legend()
    plt.xlabel('Leaf conductance weight')
    plt.ylabel(ylabel)
    plt.savefig('../../plots/sensitivity/kmax/'+file_prefix+'Leaf_conductance_weight.png')
    plt.close()

    # Plot PLC as a function of leaf weight
    plt.plot(kmax_weight, kmax_weight_median, c = 'black')
    plt.fill_between(kmax_weight, kmax_weight_plus_std, kmax_weight_minus_std, color = None, facecolor = 'lightgrey')
    """plt.plot(kmax_weight, kmax_weight_min, c = 'grey', linestyle = ':')
    plt.plot(kmax_weight, kmax_weight_max, c = 'grey', linestyle = ':')"""

    plt.plot(kmax_weight, PLC_array[leaf_weight_default_index, :, k_threshold_default_index], c ='blue')
    plt.scatter(kmax_weight[kmax_weight_default_index],
                PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index])

    #plt.legend()
    plt.xlabel('New Kmax weight')
    plt.ylabel(ylabel)
    plt.savefig('../../plots/sensitivity/kmax/'+file_prefix+'New_Kmax_weight.png')
    plt.close()

    # Plot PLC as a function of conductance threshold
    plt.plot(k_threshold, k_threshold_median, c = 'black')
    plt.fill_between(k_threshold, k_threshold_plus_std, k_threshold_minus_std, color = None, facecolor = 'lightgrey')
    """plt.plot(k_threshold, k_threshold_min, c = 'grey', linestyle = ':')
    plt.plot(k_threshold, k_threshold_max, c = 'grey', linestyle = ':')"""

    plt.plot(k_threshold, PLC_array[leaf_weight_default_index, kmax_weight_default_index, :], c ='blue')
    plt.scatter(k_threshold[k_threshold_default_index],
                PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index])

    #plt.legend()
    plt.xlabel('Conductance change threshold (fraction of kmax)')
    plt.ylabel(ylabel)
    plt.savefig('../../plots/sensitivity/kmax/'+file_prefix+'k_threshold.png')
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

# -- Plot combined figure

# -- Get maximum and minimum values across each axis --
leaf_weight_Max_PLC_plus_std  = np.percentile(Max_PLC_array, 84, axis = (1, 2))
leaf_weight_Max_PLC_median    = np.percentile(Max_PLC_array, 50, axis = (1, 2))
leaf_weight_Max_PLC_minus_std = np.percentile(Max_PLC_array, 16, axis = (1, 2))

kmax_weight_Max_PLC_plus_std  = np.percentile(Max_PLC_array, 84, axis = (0, 2))
kmax_weight_Max_PLC_median    = np.percentile(Max_PLC_array, 50, axis = (0, 2))
kmax_weight_Max_PLC_minus_std = np.percentile(Max_PLC_array, 16, axis = (0, 2))

k_threshold_Max_PLC_plus_std  = np.percentile(Max_PLC_array, 84, axis = (0, 1))
k_threshold_Max_PLC_median    = np.percentile(Max_PLC_array, 50, axis = (0, 1))
k_threshold_Max_PLC_minus_std = np.percentile(Max_PLC_array, 16, axis = (0, 1))

leaf_weight_Final_PLC_plus_std  = np.percentile(Final_PLC_array, 84, axis=(1, 2))
leaf_weight_Final_PLC_median    = np.percentile(Final_PLC_array, 50, axis=(1, 2))
leaf_weight_Final_PLC_minus_std = np.percentile(Final_PLC_array, 16, axis=(1, 2))

kmax_weight_Final_PLC_plus_std  = np.percentile(Final_PLC_array, 84, axis=(0, 2))
kmax_weight_Final_PLC_median    = np.percentile(Final_PLC_array, 50, axis=(0, 2))
kmax_weight_Final_PLC_minus_std = np.percentile(Final_PLC_array, 16, axis=(0, 2))

k_threshold_Final_PLC_plus_std  = np.percentile(Final_PLC_array, 84, axis=(0, 1))
k_threshold_Final_PLC_median    = np.percentile(Final_PLC_array, 50, axis=(0, 1))
k_threshold_Final_PLC_minus_std = np.percentile(Final_PLC_array, 16, axis=(0, 1))

# Identify index closest to default values
leaf_weight_default_index = min(range(len(leaf_weight)), key=lambda i: abs(leaf_weight[i] - leaf_weight_default))
kmax_weight_default_index = min(range(len(kmax_weight)), key=lambda i: abs(kmax_weight[i] - kmax_weight_default))
k_threshold_default_index = min(range(len(k_threshold)), key=lambda i: abs(k_threshold[i] - k_threshold_default))

#fig, axs = plt.subplots(nrows = 2, ncols= 3, sharey = True, sharex = "col", figsize=figsize)
fig, axs = plt.subplots(nrows = 1, ncols= 3, sharey = True, sharex = "col", figsize=(16,6))

# Plot leaf weight
axs[0].plot(leaf_weight, leaf_weight_Max_PLC_median, c = 'black')
#axs[0,0].fill_between(leaf_weight, leaf_weight_Max_PLC_plus_std, leaf_weight_Max_PLC_minus_std, color = None, facecolor = 'lightgrey')

#axs[1,0].plot(leaf_weight, leaf_weight_Final_PLC_median, c = 'black')
#axs[1,0].fill_between(leaf_weight, leaf_weight_Final_PLC_plus_std, leaf_weight_Final_PLC_minus_std, color = None, facecolor = 'lightgrey')

# Plot new kmax weight
axs[1].plot(kmax_weight, kmax_weight_Max_PLC_median, c = 'black')
#axs[0,1].fill_between(kmax_weight, kmax_weight_Max_PLC_plus_std, kmax_weight_Max_PLC_minus_std, color = None, facecolor = 'lightgrey')

#axs[1,1].plot(kmax_weight, kmax_weight_Final_PLC_median, c = 'black')
#axs[1,1].fill_between(kmax_weight, kmax_weight_Final_PLC_plus_std, kmax_weight_Final_PLC_minus_std, color = None, facecolor = 'lightgrey')

# Plot k-threshold
axs[2].plot(k_threshold, k_threshold_Max_PLC_median, c = 'black')
#axs[0,2].fill_between(k_threshold, k_threshold_Max_PLC_plus_std, k_threshold_Max_PLC_minus_std, color = None, facecolor = 'lightgrey')

#axs[1,2].plot(k_threshold, k_threshold_Final_PLC_median, c = 'black')
#axs[1,2].fill_between(k_threshold, k_threshold_Final_PLC_plus_std, k_threshold_Final_PLC_minus_std, color = None, facecolor = 'lightgrey')

# add chosen weights as line
axs[0].vlines(x = leaf_weight_default, ymin = 0, ymax = 100, color = 'grey', ls = '--')
axs[1].vlines(x = kmax_weight_default, ymin = 0, ymax = 100, color = 'grey', ls = '--')
axs[2].vlines(x = k_threshold_default, ymin = 0, ymax = 100, color = 'grey', ls = '--')
"""axs[1,0].vlines(x = leaf_weight_default, ymin = 0, ymax = 100, color = 'grey', ls = '--')
axs[1,1].vlines(x = kmax_weight_default, ymin = 0, ymax = 100, color = 'grey', ls = '--')
axs[1,2].vlines(x = k_threshold_default, ymin = 0, ymax = 100, color = 'grey', ls = '--')"""

# Add chosen weights PLC values
axs[0].scatter(leaf_weight[leaf_weight_default_index],
                 Max_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index],
                 c = 'grey', s = 50)
axs[1].scatter(kmax_weight[kmax_weight_default_index],
                 Max_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index],
                 c = 'grey', s = 50)
axs[2].scatter(k_threshold[k_threshold_default_index],
                 Max_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index],
                 c = 'grey', s = 50)
"""axs[1,0].scatter(leaf_weight[leaf_weight_default_index],
                 Final_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index],
                 c = 'grey', s = 50)
axs[1,1].scatter(kmax_weight[kmax_weight_default_index],
                 Final_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index],
                 c = 'grey', s = 50)
axs[1,2].scatter(k_threshold[k_threshold_default_index],
                 Final_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index],
                 c = 'grey', s = 50)"""


plt.subplots_adjust(hspace=0, wspace=0.15, bottom = 0.15, top = 0.95, left = 0.1, right = 0.95)

# Set x-range
axs[0].set_xlim(leaf_weight[0], leaf_weight[-1])
axs[1].set_xlim(kmax_weight[0], kmax_weight[-1])
axs[2].set_xlim(k_threshold[0], k_threshold[-1])

# Set y-range
axs[0].set_ylim(0,100)

# Add axis labels
# x-axis labels
axs[0].set_xlabel("$w_{l}$", **axis_txt)
axs[1].set_xlabel("$w_{k_{stem}}$", **axis_txt)
axs[2].set_xlabel("$\\Delta_{k_{max}}$ (fraction of $k_{max}$)", **axis_txt)

# y-axis labels
axs[0].set_ylabel("Maximum PLC\nreached ($\%$)", **axis_txt)
#axs[1,0].set_ylabel("PLC post 2022 ($\%$)", **axis_txt)

# Add letter labels to plots
axs[0].text(0.88, 0.90, '(a)', transform=axs[0].transAxes, **axis_txt)
axs[1].text(0.88, 0.90, '(b)', transform=axs[1].transAxes, **axis_txt)
axs[2].text(0.88, 0.90, '(c)', transform=axs[2].transAxes, **axis_txt)
"""axs[1,0].text(0.88, 0.90, '(d)', transform=axs[1,0].transAxes, **axis_txt)
axs[1,1].text(0.88, 0.90, '(e)', transform=axs[1,1].transAxes, **axis_txt)
axs[1,2].text(0.88, 0.90, '(f)', transform=axs[1,2].transAxes, **axis_txt)"""

axs[0].tick_params(**tick_text)
axs[0].tick_params(**tick_text)
axs[1].tick_params(**tick_text)
axs[2].tick_params(**tick_text)

plt.savefig('../../plots/sensitivity/kmax/Weighting_sensitivity.png')
plt.close()

# -- Plot weighted scatter plot --

fig, axs = plt.subplots(nrows = 2, ncols= 3, sharey = True, sharex = "col", figsize=figsize)

axs[0,0].scatter(sensitivity_data[' leaf_weight'], sensitivity_data[' maximum PLC (%)'],
                 c = 'grey', alpha = 0.5, edgecolors = 'none', s = 100)
axs[0,1].scatter(sensitivity_data[' kmax_weight'], sensitivity_data[' maximum PLC (%)'],
                 c = 'grey', alpha = 0.5, edgecolors = 'none', s = 100)
axs[0,2].scatter(sensitivity_data[' k_threshold'], sensitivity_data[' maximum PLC (%)'],
                 c = 'grey', alpha = 0.5, edgecolors = 'none', s = 100)

axs[1,0].scatter(sensitivity_data[' leaf_weight'], sensitivity_data[' final PLC (%)'],
                 c = 'grey', alpha = 0.5, edgecolors = 'none', s = 100)
axs[1,1].scatter(sensitivity_data[' kmax_weight'], sensitivity_data[' final PLC (%)'],
                 c = 'grey', alpha = 0.5, edgecolors = 'none', s = 100)
axs[1,2].scatter(sensitivity_data[' k_threshold'], sensitivity_data[' final PLC (%)'],
                 c = 'grey', alpha = 0.5, edgecolors = 'none', s = 100)

# Plot median
axs[0,0].plot(leaf_weight, leaf_weight_Max_PLC_median, c = 'black', lw = 5)
axs[0,1].plot(kmax_weight, kmax_weight_Max_PLC_median, c = 'black', lw = 5)
axs[0,2].plot(k_threshold, k_threshold_Max_PLC_median, c = 'black', lw = 5)

axs[1,0].plot(leaf_weight, leaf_weight_Final_PLC_median, c = 'black', lw = 5)
axs[1,1].plot(kmax_weight, kmax_weight_Final_PLC_median, c = 'black', lw = 5)
axs[1,2].plot(k_threshold, k_threshold_Final_PLC_median, c = 'black', lw = 5)

plt.subplots_adjust(hspace=0, wspace=0.15, bottom = 0.15, top = 0.95, left = 0.1, right = 0.95)

# Set x-range
axs[1,0].set_xlim(-0.05, 1.05)
axs[1,1].set_xlim(-0.005, 0.105)
axs[1,2].set_xlim(-0.005, 0.105)

# Set y-range
axs[0,0].set_ylim(-5,100)

# Add axis labels
# x-axis labels
axs[1,0].set_xlabel("$w_{l}$", **axis_txt)
axs[1,1].set_xlabel("$w_{k_{stem}}$", **axis_txt)
axs[1,2].set_xlabel("$\\Delta_{k_{max}}$ (fraction of $k_{max}$)", **axis_txt)

# y-axis labels
axs[0,0].set_ylabel("Maximum PLC\nreached ($\%$)", **axis_txt)
axs[1,0].set_ylabel("PLC post 2022 ($\%$)", **axis_txt)

# Add letter labels to plots
axs[0,0].text(0.01, 0.90, '(a)', transform=axs[0,0].transAxes, **axis_txt)
axs[0,1].text(0.01, 0.90, '(b)', transform=axs[0,1].transAxes, **axis_txt)
axs[0,2].text(0.01, 0.90, '(c)', transform=axs[0,2].transAxes, **axis_txt)
axs[1,0].text(0.01, 0.90, '(d)', transform=axs[1,0].transAxes, **axis_txt)
axs[1,1].text(0.01, 0.90, '(e)', transform=axs[1,1].transAxes, **axis_txt)
axs[1,2].text(0.01, 0.90, '(f)', transform=axs[1,2].transAxes, **axis_txt)

axs[0,0].tick_params(**tick_text)
axs[1,0].tick_params(**tick_text)
axs[1,1].tick_params(**tick_text)
axs[1,2].tick_params(**tick_text)

plt.savefig('../../plots/sensitivity/kmax/Weighting_sensitivity_density_scatter.png')
plt.close()

# -- Identify weights for median PLC --
# First get the median
median_of_Max_PLC = np.percentile(Max_PLC_array, 50)
median_of_final_PLC = np.percentile(Final_PLC_array, 50)

median_of_Max_PLC_2 = np.percentile(sensitivity_data[' maximum PLC (%)'].values, 50)
median_of_final_PLC_2 = np.percentile(sensitivity_data[' final PLC (%)'].values, 50)

# Find the associated indices
indices_of_median_of_Max_PLC = np.unravel_index(np.argmin(np.abs(Max_PLC_array - median_of_Max_PLC).flatten()),
                                                Max_PLC_array.shape)
indices_of_median_of_final_PLC = np.unravel_index(np.argmin(np.abs(Final_PLC_array - median_of_final_PLC)),
                                                  Final_PLC_array.shape)

indices_of_median_of_Max_PLC_2 = np.where(np.abs(sensitivity_data[' maximum PLC (%)'].values - median_of_Max_PLC_2) < 0.0001)
indices_of_median_of_final_PLC_2 = np.where(np.abs(sensitivity_data[' final PLC (%)'].values - median_of_final_PLC_2) < 0.0001)

print("Median of max PLC index: ", indices_of_median_of_Max_PLC)
print("Median of final PLC index: ", indices_of_median_of_final_PLC)

# Print out the asociated weighting values
print(f"\nmedian Max PLC: {median_of_Max_PLC}")
print(f"associated leaf weight: {leaf_weight[indices_of_median_of_Max_PLC[0]]}")
print(f"associated new kmax weight: {kmax_weight[indices_of_median_of_Max_PLC[1]]}")
print(f"associated k threshold: {k_threshold[indices_of_median_of_Max_PLC[2]]}")

print(f"\nmedian Final PLC: {median_of_final_PLC}")
print(f"associated leaf weight: {leaf_weight[indices_of_median_of_final_PLC[0]]}")
print(f"associated new kmax weight: {kmax_weight[indices_of_median_of_final_PLC[1]]}")
print(f"associated k threshold: {k_threshold[indices_of_median_of_final_PLC[2]]}")

print(indices_of_median_of_Max_PLC_2)
print(f"\nmedian Max PLC: {median_of_Max_PLC_2}")
print(f"associated leaf weight: {sensitivity_data[' leaf_weight'].values[indices_of_median_of_Max_PLC_2]}")
print(f"associated new kmax weight: {sensitivity_data[' kmax_weight'].values[indices_of_median_of_Max_PLC_2]}")
print(f"associated k threshold: {sensitivity_data[' k_threshold'].values[indices_of_median_of_Max_PLC_2]}")

print(indices_of_median_of_final_PLC_2)
print(f"\nmedian Final PLC: {median_of_final_PLC_2}")
print(f"associated leaf weight: {sensitivity_data[' leaf_weight'].values[indices_of_median_of_final_PLC_2]}")
print(f"associated new kmax weight: {sensitivity_data[' kmax_weight'].values[indices_of_median_of_final_PLC_2]}")
print(f"associated k threshold: {sensitivity_data[' k_threshold'].values[indices_of_median_of_final_PLC_2]}")

# Print out the asociated weighting values
print(f"\nTarget parameter values Max PLC: {Max_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index]}")
print(f"Target parameter values Final PLC: {Final_PLC_array[leaf_weight_default_index, kmax_weight_default_index, k_threshold_default_index]}")
print(f"associated leaf weight: {leaf_weight[leaf_weight_default_index]}")
print(f"associated new kmax weight: {kmax_weight[kmax_weight_default_index]}")
print(f"associated k threshold: {k_threshold[k_threshold_default_index]}")

Max_PLC_choice = sensitivity_data.iloc[((sensitivity_data[" leaf_weight"].values == leaf_weight_default)
                                        & (sensitivity_data[" kmax_weight"].values == kmax_weight_default)
                                        & (sensitivity_data[" k_threshold"].values == k_threshold_default))]
print(Max_PLC_choice)