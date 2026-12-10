from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_mean, plot_daily_total
from JULES_Plotting_and_Analysis.src.data_conversions.average_pfts import mean_pfts
from JULES_Plotting_and_Analysis.src.data_conversions.to_daily_value import to_daily_total, to_daily_mean
from matplotlib.lines import lineStyles
from matplotlib.patches import ConnectionPatch

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import copy as cp
from scipy.stats import alpha

from profit_optimisation_model.src.HydraulicConductanceModels.cumulative_Weibull_distribution_model \
    import cumulative_Weibull_distribution_from_conductance_loss_at_given_water_potentials

# Plot formatting options
figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 23, 'fontweight': 'bold'}
legend_txt = {'fontsize': 20}
tick_text  = {'labelsize': 20}

linewidth = 4

output_address = "../plots/schematics/"

# -- Explination plot for full trunk conductance impairment ------------------------

# - Setup the conductance model --

# Parameters
vulnerability_curve_paging = 0.1
n_curves = 4

k_max = 1.
P50 = -3.
P88 = -4.

CWDist = cumulative_Weibull_distribution_from_conductance_loss_at_given_water_potentials(k_max, P50, P88, 0.5, 0.88)

# -- Calculate water potential with height --
psi_root_extreme = -2.
psi_leaf_extreme = -4.
psi_root = -0.1
psi_leaf = -2.5
N_points = 1000

# Get conductance distribution
psi_dist = np.linspace(0., -5., 1000)
k_dist = (1-vulnerability_curve_paging)*CWDist.conductance(psi_dist) + vulnerability_curve_paging/2

# Function to calculate the water potential along the trunk.
def calc_height_dependencies_impaired_k(psi_root, psi_leaf, N_points, conductance_model, k_cap,
                                        N_steps=1000000, tolerance=1e-8):
    psi_current = np.linspace(psi_root, psi_leaf, N_points + 2)

    psi_means_for_k = (psi_current[1:] + psi_current[:-1]) / 2
    k_current = conductance_model.conductance(psi_means_for_k)

    E_current = k_current * (psi_current[1:] - psi_current[:-1])

    i = 0

    for i in range(N_steps):
        # Update the water potential at each point
        psi_current[1:-1] = (psi_current[:-2] * k_current[:-1] + psi_current[2:] * k_current[1:]) / (
                    k_current[:-1] + k_current[1:])

        # Update the conductance between each point
        psi_means_for_k = (psi_current[1:] + psi_current[:-1]) / 2
        k_current = conductance_model.conductance(psi_means_for_k)

        # Cap the conductance
        k_current = np.minimum(k_current, k_cap)

        # Calculate the transpiration between each point
        E_current = k_current * (psi_current[1:] - psi_current[:-1])

        # Check for convergence
        if np.all(np.abs(E_current[0] - E_current[-1]) < tolerance):
            break

    print('Finished at step', i, 'of', N_steps)

    return psi_current, k_current, E_current


# Calculate the water potential, conductance and transpiration along the trunk
print("Calculating height dependencies for extreme case")
psi_extreme, k_extreme, E_extreme = calc_height_dependencies_impaired_k(psi_root_extreme, psi_leaf_extreme,
                                                                        N_points, CWDist,
                                                                        k_max * np.ones(N_points+1),
                                                                        N_steps=1000000, tolerance=1e-5)
print("Calculating height dependencies for impaired case")
psi_impaired, k_impaired, E_impaired = calc_height_dependencies_impaired_k(psi_root, psi_leaf,
                                                                           N_points, CWDist,
                                                                           cp.deepcopy(k_extreme),
                                                                           N_steps=1000000, tolerance=1e-5)
print("Finished calculating height dependencies")

# -- Identify overlap between vulnerability curve overlays and the extremum case --
height = np.linspace(0, 1, N_points)
current_index_k_dist = 0
current_index_extreme = 0

intercepts_psi = []
intercepts_height = []

for i in range(0, n_curves):
    while(height[current_index_extreme] < (i+k_dist[current_index_k_dist])/n_curves):

        while(psi_extreme[current_index_extreme] < psi_dist[current_index_k_dist]):
            current_index_k_dist = min(current_index_k_dist + 1, len(k_dist) - 1)

        current_index_extreme = min(current_index_extreme + 1, len(k_extreme) - 1)

    # Add extream overlap position
    intercepts_psi.append((psi_extreme[current_index_extreme] + psi_dist[current_index_k_dist]) / 2)
    intercepts_height.append((height[current_index_extreme] + (i+k_dist[current_index_k_dist])/n_curves) / 2)

    # Add impaired overlap position
    intercepts_psi.append(psi_impaired[current_index_extreme])
    intercepts_height.append((height[current_index_extreme] + (i + k_dist[current_index_k_dist]) / n_curves) / 2)

# -- Plot water potential with height --
plt.plot(psi_extreme, np.linspace(0, 1, len(psi_extreme)),
         linewidth = linewidth, label="Extreme", zorder = 1, c = 'blue')
plt.plot(psi_impaired, np.linspace(0, 1, len(psi_impaired)),
         linewidth = linewidth, label="Impaired", zorder = 2, c = 'orange')


for i in range(0, n_curves):
    # Plot the vulnerability curve overlays
    plt.plot(psi_dist, (i+k_dist)/n_curves,
             linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0)

    # Plot the impaired component
    plt.plot([intercepts_psi[2*i], 0.], [intercepts_height[2*i], intercepts_height[2*i]],
             linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0, linestyle = '--')

plt.scatter(intercepts_psi, intercepts_height,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

# - Format figure -
#plt.legend(frameon = False, loc = 'lower left', **legend_txt)
plt.xlabel("Leaf water potential ($MPa$)", wrap=True, **axis_txt)
plt.ylabel("Fractional height along trunk ($-$)", wrap=True, **axis_txt)
plt.gcf().set_size_inches((6., 8.))
plt.text(0.01, 0.95, '(a)', transform=plt.gca().transAxes, **axis_txt)
plt.savefig(f'{output_address}Whole_trunk_impairment_height_schematic_old.png', dpi = 300)
plt.close()

# --- Plot new schematic ---
n_slices = 4
# Plot two columns with a full size figure on the left and four small figures on the right
fig, axd = plt.subplot_mosaic([['left', f'right_{i}'] for i in range(0, n_slices)],
                              sharex=True, sharey=False, figsize=(12, 9))

k_dist_full = CWDist.conductance(psi_dist)

# -- Plot water potential with height --
axd['left'].plot(psi_extreme, np.linspace(0, 1, len(psi_extreme)),
            linewidth = linewidth, label="Moderate VPD event", zorder = 1, c = 'blue')
axd['left'].plot(psi_impaired, np.linspace(0, 1, len(psi_impaired)),
            linewidth = linewidth, label="Extreme VPD event" , zorder = 2, c = 'orange')


indecies = np.linspace(len(psi_extreme)-1, 0, n_slices).astype(int)
for i in range(n_slices):
    print("Plotting slice ", i)
    psi_index = indecies[i]

    # -- Plot the PLC curves --
    impaired_conductance = CWDist.conductance(psi_extreme[psi_index])

    # Plot the vulnerability curve overlays
    axd[f'right_{i}'].plot(psi_dist, k_dist_full, c='grey', alpha = 0.7, zorder = 0, linewidth = linewidth)
    axd[f'right_{i}'].hlines(impaired_conductance, xmin = 0, xmax= psi_extreme[psi_index],
                             colors='grey', alpha = 0.7, linewidth=linewidth, linestyle = "--")

    # Plot water potential lines for the extreme and impaired cases
    axd[f'right_{i}'].vlines(psi_extreme[psi_index], ymin = 0, ymax= max(k_dist_full),
                             colors='blue', linewidth=linewidth)
    axd[f'right_{i}'].vlines(psi_impaired[psi_index], ymin = 0, ymax= max(k_dist_full),
                             colors='orange', linewidth=linewidth)

    # Plot conductance points
    axd[f'right_{i}'].scatter(psi_extreme[psi_index], impaired_conductance,
                              s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)
    axd[f'right_{i}'].scatter(psi_impaired[psi_index], impaired_conductance,
                              s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

    # -- Plot height markers --
    axd['left'].hlines(i/(n_slices-1), xmin = 0, xmax= -5, colors='grey', alpha = 0.7, zorder = 0, linewidth=linewidth)

plt.xlim(-4.5, 0)

# Format figure
# remove vertical spacing
plt.subplots_adjust(wspace=0.05)

axd['left'].set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)
axd['left'].set_ylabel("Fractional height along trunk ($-$)", wrap=True, **axis_txt)

axd[f'right_{n_slices - 1}'].set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)

# Move the y-axis ticks to the right for the right plots
for i in range(n_slices):
    axd[f'right_{i}'].yaxis.tick_right()

# Add single axis label to the right figures
plt.text(0.95, 0.5, "Hydraulic conductance ($mmol\ m^{-2}\ s^{-1}\ MPa^{-1}$)", wrap=True, transform=plt.gcf().transFigure, rotation=270, va='center', ha='center', **axis_txt)

# Add lines to indicate relationship between the left and right plots
for i in range(n_slices):
    con1 = ConnectionPatch(xyA=(0, (n_slices - i - 1)/(n_slices-1)), xyB=(0, 0), coordsA="data", coordsB="axes fraction",
                          axesA=axd['left'], axesB=axd[f'right_{i}'], color="grey", alpha = 0.7, linewidth=linewidth)
    axd['left'].add_artist(con1)

    con2 = ConnectionPatch(xyA=(0, (n_slices - i - 1) / (n_slices - 1)), xyB=(0, 1), coordsA="data",
                           coordsB="axes fraction",
                           axesA=axd['left'], axesB=axd[f'right_{i}'], color="grey", alpha=0.7, linewidth=linewidth)
    axd['left'].add_artist(con2)

# Label each plot
axd['left'].text(0.01, 0.96, '(a)', transform=axd['left'].transAxes, **axis_txt)
for i in range(n_slices):
    axd[f'right_{i}'].text(0.01, 0.82, f'({chr(98+i)})', transform=axd[f'right_{i}'].transAxes, **axis_txt)

plt.savefig(f'{output_address}Whole_trunk_impairment_height_schematic.png', dpi = 300)
plt.close()

# -- Plot impaired vulnerability curve --

k_dist = CWDist.conductance(psi_dist)

matching_points_id = [i for i in range(0,len(k_extreme), int(len(k_extreme)/3))]
print(matching_points_id)

intercepts_psi_extreme = psi_extreme[matching_points_id]
intercepts_k_extreme = k_extreme[matching_points_id]

intercepts_psi_impaired = psi_impaired[matching_points_id]
intercepts_k_impaired = k_impaired[matching_points_id]

# plot vulnerability curves
# Unimpaired
plt.plot(psi_dist, k_dist, linewidth = linewidth, c='grey', zorder = 0)
# Extreme
plt.plot(psi_extreme[:-1], k_extreme, linewidth = linewidth, c='blue', zorder = 1)
# Impaired
plt.plot(psi_impaired[:-1], k_impaired, linewidth = linewidth, c='orange', zorder = 1)

# Add equal height points
plt.scatter(intercepts_psi_extreme, intercepts_k_extreme,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)
plt.scatter(intercepts_psi_impaired, intercepts_k_impaired,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

# Add horizontal impaired conductance lines
for i in range(4):
    plt.plot([0, intercepts_psi_extreme[i]], [intercepts_k_extreme[i], intercepts_k_extreme[i]],
             linewidth = linewidth, c='grey', zorder = 0, linestyle = "--")


plt.xlabel("Leaf water potential ($MPa$)", wrap=True, **axis_txt)
plt.ylabel("Conductance \n($mmol m^{-2} s^{-1} MPa^{-1}$)", wrap=True, **axis_txt)
plt.gcf().set_size_inches((8.,6.))
plt.subplots_adjust(left = 0.14, right = 0.98)
plt.text(0.01, 0.93, '(f)', transform=plt.gca().transAxes, **axis_txt)
plt.savefig(f'{output_address}Whole_trunk_impairment_vulnerability_curve.png', dpi = 300)
plt.close()

# -- Extreme VPD plot --------------------------------------------------------------

# - Sett up the conductance model --

# Parameters
vulnerability_curve_paging = 0.1
n_curves = 4

k_max = 1.
P50 = -3.
P88 = -4.

CWDist = cumulative_Weibull_distribution_from_conductance_loss_at_given_water_potentials(k_max, P50, P88, 0.5, 0.88)

# -- Calculate water potential with height --
psi_root = -1.0
psi_leaf = [-3., -4.]
N_points = 1000

# Get conductance distribution
psi_dist = np.linspace(0., -5., 1000)
k_dist = (1-vulnerability_curve_paging)*CWDist.conductance(psi_dist) + vulnerability_curve_paging/2

# Calculate the water potential, conductance and transpiration along the trunk
print("Calculating height dependencies for leaf psi 1")
psi_1, k_1, E_1 = calc_height_dependencies_impaired_k(psi_root, psi_leaf[0],
                                                      N_points, CWDist,
                                                      k_max * np.ones(N_points+1),
                                                      N_steps=1000000, tolerance=1e-5)
print("Calculating height dependencies for leaf psi 2")
psi_2, k_2, E_2 = calc_height_dependencies_impaired_k(psi_root, psi_leaf[1],
                                                      N_points, CWDist,
                                                      k_max * np.ones(N_points+1),
                                                      N_steps=1000000, tolerance=1e-5)

print("Finished calculating height dependencies")

# -- Identify overlap between vulnerability curve overlays and the extremum case --
height = np.linspace(0, 1, N_points)

intercepts_psi = []
intercepts_height = []

# Find intercepts for psi_1
current_index_k_dist = 0
current_index_psi = 0
for i in range(0, n_curves):
    while(height[current_index_psi] < (i+k_dist[current_index_k_dist])/n_curves):

        while(psi_1[current_index_psi] < psi_dist[current_index_k_dist]):
            current_index_k_dist = min(current_index_k_dist + 1, len(k_dist) - 1)

        current_index_psi = min(current_index_psi + 1, len(k_extreme) - 1)

    # Add extream overlap position
    intercepts_psi.append((psi_1[current_index_psi] + psi_dist[current_index_k_dist]) / 2)
    intercepts_height.append((height[current_index_psi] + (i+k_dist[current_index_k_dist])/n_curves) / 2)

# Find intercepts for psi_2
current_index_k_dist = 0
current_index_psi = 0
for i in range(0, n_curves):
    while(height[current_index_psi] < (i+k_dist[current_index_k_dist])/n_curves):

        while(psi_2[current_index_psi] < psi_dist[current_index_k_dist]):
            current_index_k_dist = min(current_index_k_dist + 1, len(k_dist) - 1)

        current_index_psi = min(current_index_psi + 1, len(k_extreme) - 1)

    # Add extream overlap position
    intercepts_psi.append((psi_2[current_index_psi] + psi_dist[current_index_k_dist]) / 2)
    intercepts_height.append((height[current_index_psi] + (i+k_dist[current_index_k_dist])/n_curves) / 2)

# -- Plot water potential with height --
plt.plot(psi_1, np.linspace(0, 1, len(psi_1)),
         linewidth = linewidth, label="Moderate VPD event", zorder = 1, c = '#2ca02c')
plt.plot(psi_2, np.linspace(0, 1, len(psi_2)),
         linewidth = linewidth, label="Extreme VPD event" , zorder = 2, c = '#ff7f0e')

plt.plot(psi_dist, (k_dist)/n_curves,
         linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0, label = 'Vulnerability curve')

for i in range(1, n_curves):
    # Plot the vulnerability curve overlays
    plt.plot(psi_dist, (i+k_dist)/n_curves,
             linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0)

for i in range(0, 2*n_curves):
    # Plot the impaired component
    plt.plot([intercepts_psi[i], 0.], [intercepts_height[i], intercepts_height[i]],
             linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0, linestyle = '--')

plt.scatter(intercepts_psi, intercepts_height,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

# - Format figure -
legend = plt.legend(loc = 'lower left', facecolor = 'white', framealpha = 0.8, edgecolor = 'white', **legend_txt)

plt.xlabel("Leaf water potential (MPa)", wrap=True, **axis_txt)
plt.ylabel("Fractional height along trunk", wrap=True, **axis_txt)
plt.gcf().set_size_inches((6., 8.))
plt.savefig(f'{output_address}VPD_full_trunk_impairment_schematic.png', dpi = 300)
plt.close()

# -- Combine plot of Extreme VPD plot and PLC curves ----------------------------------------------------

psi_r = -0.0
psi_l = -2.5

# Create the water potential range
psi_healthy, k_healthy, E_healthy = calc_height_dependencies_impaired_k(psi_r, psi_l,
                                                                        N_points,
                                                                        CWDist,
                                                                        k_max * np.ones(N_points+1),
                                                                        N_steps=1000000,
                                                                        tolerance=1e-5)

psi_impaired_1, k_impaired_1, E_impaired_1 = calc_height_dependencies_impaired_k(psi_r, psi_l,
                                                                                 N_points,
                                                                                 CWDist,
                                                                                 k_1,
                                                                                 N_steps=1000000,
                                                                                 tolerance=1e-5)

psi_impaired_2, k_impaired_2, E_impaired_2 = calc_height_dependencies_impaired_k(psi_r, psi_l,
                                                                                 N_points,
                                                                                 CWDist,
                                                                                 k_2,
                                                                                 N_steps=1000000,
                                                                                 tolerance=1e-5)

# Calculate the transpiration reduction under the same conditions (same psi range)
E_impaired_loss_1 = (1 - E_impaired_1[-1] / E_healthy[-1]) * 100
E_impaired_loss_2 = (1 - E_impaired_2[-1] / E_healthy[-1]) * 100

print("Transpiration reduction for extreme event: ", E_impaired_loss_1, "%")
print("Transpiration reduction for repeated extreme events: ", E_impaired_loss_2, "%")

# --- Plot the figure ---
fig, axs = plt.subplots(1, 2, width_ratios = [1, 1.5])

# -- Plot water potential with height --
axs[0].plot(psi_1, np.linspace(0, 1, len(psi_1)),
            linewidth = linewidth, label="Moderate VPD event", zorder = 1, c = '#2ca02c')
axs[0].plot(psi_2, np.linspace(0, 1, len(psi_2)),
            linewidth = linewidth, label="Extreme VPD event" , zorder = 2, c = '#ff7f0e')

axs[0].plot(psi_dist, (k_dist)/n_curves,
            linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0, label = 'Vulnerability curve')

for i in range(1, n_curves):
    # Plot the vulnerability curve overlays
    axs[0].plot(psi_dist, (i+k_dist)/n_curves,
                linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0)

for i in range(0, 2*n_curves):
    # Plot the impaired component
    axs[0].plot([intercepts_psi[i], 0.], [intercepts_height[i], intercepts_height[i]],
                linewidth = linewidth, c='grey', alpha = 0.7, zorder = 0, linestyle = '--')

axs[0].scatter(intercepts_psi, intercepts_height,
               s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

# - Format figure -
legend = axs[0].legend(loc = 'lower left', facecolor = 'white', framealpha = 0.8, edgecolor = 'white', **legend_txt)

axs[0].set_title("(a)", loc = 'left', y=0.92, x = 0.02, **axis_txt)
axs[0].set_xlabel("Water potential (MPa)", x = 1.2, **axis_txt)
axs[0].set_ylabel("Fractional height along trunk", wrap=True, **axis_txt)

# - Plot the PLC curves -
axs[1].plot(psi_healthy[:-1], k_healthy,
            label='Healthy curve', linewidth=4, zorder=1)
axs[1].plot(psi_impaired_1[:-1], k_impaired_1,
            label='Moderate VPD event', linewidth = 4, zorder=1, c = '#2ca02c')
axs[1].plot(psi_impaired_1[:-1], k_impaired_2,
            label='Extreme VPD event', linewidth = 4, zorder=1, c = '#ff7f0e')

# Add grey patch to show trees operating range
#plt.fill_between([psi_r, psi_l], -1, 2, color='lightgrey', alpha=0.5, zorder=0)

# Format figure
legend_txt = {'fontsize': 18}
axs[1].legend(loc = 'lower right', frameon = False, **legend_txt)

axs[1].set_title("(b)", loc = 'left', y=0.92, x = 0.02, **axis_txt)
#axs[1].set_xlabel('Water potential (MPa)', **axis_txt)
axs[1].set_ylabel('Hydraulic conductance\n(mmol m$^{-2}$ s$^{-1}$)', **axis_txt)

# -- Save figure --
plt.subplots_adjust(wspace=0.3)
plt.gcf().set_size_inches((15., 7.))
plt.savefig(f'{output_address}Impairement_schimatic.png', dpi=300)
plt.close()