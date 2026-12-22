from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
from JULES_Plotting_and_Analysis.src.plotting.plot_daily import plot_daily_mean, plot_daily_total
from JULES_Plotting_and_Analysis.src.data_conversions.average_pfts import mean_pfts
from JULES_Plotting_and_Analysis.src.data_conversions.to_daily_value import to_daily_total, to_daily_mean
from matplotlib.gridspec import GridSpec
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
psi_leaf = -2.0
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

# --- Plot new schematic ---
n_slices = 4

fig = plt.figure(figsize=(18,11))

# Fig shape:
# A B .
# A C F
# A D F
# A E .

wspaces = [0.1, 0.4]

# Setup the height and the vulnerability curves for different slices.
gs_height = GridSpec(4, 3, hspace=0.2, wspace=0.1, width_ratios = [1,1,(1+wspaces[1])/(1+wspaces[0])])
height_axs = fig.add_subplot(gs_height[:, 0])
conductance_0_axs = fig.add_subplot(gs_height[0:1, 1])
conductance_1_axs = fig.add_subplot(gs_height[1:2, 1])
conductance_2_axs = fig.add_subplot(gs_height[2:3, 1])
conductance_3_axs = fig.add_subplot(gs_height[3:, 1])

conductance_axs = [conductance_0_axs, conductance_1_axs, conductance_2_axs, conductance_3_axs]

# Setup the vulnerability curve plot
# Uses a different wspace to the above.
gs_vulnerability = GridSpec(4, 3, hspace=0.1, wspace=0.4, width_ratios = [1,1,(1+wspaces[1])/(1+wspaces[0])])
vulnerability_curve_axs = fig.add_subplot(gs_vulnerability[1:3,2])

k_dist_full = CWDist.conductance(psi_dist)

# -- Plot water potential with height --
height_axs.plot(psi_extreme, np.linspace(0, 1, len(psi_extreme)),
            linewidth = linewidth, label="Moderate VPD event", zorder = 1, c = 'blue')
height_axs.plot(psi_impaired, np.linspace(0, 1, len(psi_impaired)),
            linewidth = linewidth, label="Extreme VPD event" , zorder = 2, c = 'orange')


indecies = np.linspace(len(psi_extreme)-1, 0, n_slices).astype(int)
for i in range(n_slices):
    print("Plotting slice ", i)
    psi_index = indecies[i]

    # -- Plot the PLC curves --
    impaired_conductance = CWDist.conductance(psi_extreme[psi_index])

    # Plot the vulnerability curve overlays
    conductance_axs[i].plot(psi_dist, k_dist_full, c='grey', alpha = 0.7, zorder = 0, linewidth = linewidth)
    conductance_axs[i].hlines(impaired_conductance, xmin = 0, xmax= psi_extreme[psi_index],
                             colors='grey', alpha = 0.7, linewidth=linewidth, linestyle = "--")

    # Plot water potential lines for the extreme and impaired cases
    conductance_axs[i].vlines(psi_extreme[psi_index], ymin = 0, ymax= max(k_dist_full),
                             colors='blue', linewidth=linewidth)
    conductance_axs[i].vlines(psi_impaired[psi_index], ymin = 0, ymax= max(k_dist_full),
                             colors='orange', linewidth=linewidth)

    # Plot conductance points
    conductance_axs[i].scatter(psi_extreme[psi_index], impaired_conductance,
                              s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)
    conductance_axs[i].scatter(psi_impaired[psi_index], impaired_conductance,
                              s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

    # -- Plot height markers --
    height_axs.hlines(i/(n_slices-1), xmin = 0, xmax= -5, colors='grey', alpha = 0.7, zorder = 0, linewidth=linewidth)

plt.xlim(-4.5, 0)

# Format figure
# remove vertical spacing
plt.subplots_adjust(wspace=0.05)

height_axs.set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)
height_axs.set_ylabel("Fractional height along trunk ($-$)", wrap=True, **axis_txt)

conductance_axs[n_slices - 1].set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)

# Move the y-axis ticks to the right for the right plots
for i in range(n_slices):
    conductance_axs[i].yaxis.tick_right()

# Add single axis label to the right figures
plt.text(0.635, 0.5, "Hydraulic conductance ($mmol\\ m^{-2}\\ s^{-1}\\ MPa^{-1}$)", wrap=True, transform=plt.gcf().transFigure, rotation=270, va='center', ha='center', **axis_txt)

# Add lines to indicate relationship between the left and right plots
for i in range(n_slices):
    con1 = ConnectionPatch(xyA=(0, (n_slices - i - 1)/(n_slices-1)), xyB=(0, 0), coordsA="data", coordsB="axes fraction",
                          axesA=height_axs, axesB=conductance_axs[i], color="grey", alpha = 0.7, linewidth=linewidth)
    height_axs.add_artist(con1)

    con2 = ConnectionPatch(xyA=(0, (n_slices - i - 1) / (n_slices - 1)), xyB=(0, 1), coordsA="data",
                           coordsB="axes fraction",
                           axesA=height_axs, axesB=conductance_axs[i], color="grey", alpha=0.7, linewidth=linewidth)
    height_axs.add_artist(con2)


k_dist = CWDist.conductance(psi_dist)

matching_points_id = [i for i in range(0,len(k_extreme), int(len(k_extreme)/3))]

intercepts_psi_extreme = psi_extreme[matching_points_id]
intercepts_k_extreme = k_extreme[matching_points_id]

intercepts_psi_impaired = psi_impaired[matching_points_id]
intercepts_k_impaired = k_impaired[matching_points_id]

# plot vulnerability curves
# Unimpaired
vulnerability_curve_axs.plot(psi_dist, k_dist, linewidth = linewidth, c='grey', zorder = 0)
# Extreme
vulnerability_curve_axs.plot(psi_extreme[:-1], k_extreme, linewidth = linewidth, c='blue', zorder = 1)
# Impaired
vulnerability_curve_axs.plot(psi_impaired[:-1], k_impaired, linewidth = linewidth, c='orange', zorder = 1)

# Add equal height points
vulnerability_curve_axs.scatter(intercepts_psi_extreme, intercepts_k_extreme,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)
vulnerability_curve_axs.scatter(intercepts_psi_impaired, intercepts_k_impaired,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

# Add horizontal impaired conductance lines
for i in range(4):
    vulnerability_curve_axs.plot([0, intercepts_psi_extreme[i]], [intercepts_k_extreme[i], intercepts_k_extreme[i]],
             linewidth = linewidth, c='grey', zorder = 0, linestyle = "--")

vulnerability_curve_axs.yaxis.tick_right()
vulnerability_curve_axs.yaxis.set_label_position("right")
vulnerability_curve_axs.set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)
#vulnerability_curve_axs.set_ylabel("Hydraulic conductance\n($mmol m^{-2} s^{-1} MPa^{-1}$)", wrap=False, rotation = 270, labelpad=10, **axis_txt)
plt.text(0.95, 0.5, "Hydraulic conductance\n($mmol\\ m^{-2}\\ s^{-1}\\ MPa^{-1}$)", wrap=True, transform=plt.gcf().transFigure, rotation=270, va='center', ha='center', **axis_txt)

# Update tick font properties
height_axs.tick_params(axis='both', **tick_text)
for i in range(n_slices):
    conductance_axs[i].tick_params(axis='both', **tick_text)
vulnerability_curve_axs.tick_params(axis='both', **tick_text)

# Label each plot
height_axs.text(0.01, 0.96, '(a)', transform=height_axs.transAxes, **axis_txt)
for i in range(n_slices):
    conductance_axs[i].text(0.01, 0.82, f'({chr(98+i)})', transform=conductance_axs[i].transAxes, **axis_txt)
vulnerability_curve_axs.text(0.01, 0.92, '(f)', transform=vulnerability_curve_axs.transAxes, **axis_txt)

#plt.subplots_adjust(wspace = [0.1, 0.4])
plt.savefig(f'{output_address}Whole_trunk_impairment_height_schematic.png', dpi = 300)
plt.close()

"""
------------------------------------------------------
Regrowth Impact Plotting
  Plot the impairment schematic after regrowth has
occurred.
------------------------------------------------------
"""

# Apply regrowth to the impaired trunk data.
regrowth_factor = 0.8

k_root_regrowth = regrowth_factor * k_max + (1 - regrowth_factor) * k_impaired[0]
k_leaf_regrowth = regrowth_factor * k_max + (1 - regrowth_factor) * k_impaired[-1]

print(f"Regrowth factor: {regrowth_factor}")
print(f"Regrowth root conductance: {k_root_regrowth}")
print(f"Regrowth leaf conductance: {k_leaf_regrowth}")

psi_leaf_regrowth = CWDist.water_potential_from_conductance(k_leaf_regrowth)
psi_root_regrowth = CWDist.water_potential_from_conductance(k_root_regrowth)

print(f"Regrowth root water potential: {psi_root_regrowth}")
print(f"Regrowth leaf water potential: {psi_leaf_regrowth}")

# Calculate the water potential, conductance and transpiration along the trunk
print("Calculating height dependencies for recovered extreme case")
psi_regrowth_extreme, k_regrowth_extreme, E_recovered_extreme \
    = calc_height_dependencies_impaired_k(psi_root_regrowth, psi_leaf_regrowth,
                                          N_points, CWDist,
                                          k_max * np.ones(N_points+1),
                                          N_steps=1000000, tolerance=1e-5)

print("Calculating height dependencies for recovered impaired case")
psi_regrowth_impaired, k_regrowth_impaired, E_regrowth_impaired = (
    calc_height_dependencies_impaired_k(psi_root, psi_leaf,
                                        N_points, CWDist,
                                        cp.deepcopy(k_regrowth_extreme),
                                        N_steps=1000000, tolerance=1e-5))

print("Finished calculating height dependencies")


# --- Plot new schematic ---
n_slices = 4

fig = plt.figure(figsize=(18,11))

# Fig shape:
# A B .
# A C F
# A D F
# A E .

wspaces = [0.1, 0.4]

# Setup the height and the vulnerability curves for different slices.
gs_height = GridSpec(4, 3, hspace=0.2, wspace=0.1, width_ratios = [1,1,(1+wspaces[1])/(1+wspaces[0])])
height_axs = fig.add_subplot(gs_height[:, 0])
conductance_0_axs = fig.add_subplot(gs_height[0:1, 1])
conductance_1_axs = fig.add_subplot(gs_height[1:2, 1])
conductance_2_axs = fig.add_subplot(gs_height[2:3, 1])
conductance_3_axs = fig.add_subplot(gs_height[3:, 1])

conductance_axs = [conductance_0_axs, conductance_1_axs, conductance_2_axs, conductance_3_axs]

# Setup the vulnerability curve plot
# Uses a different wspace to the above.
gs_vulnerability = GridSpec(4, 3, hspace=0.1, wspace=0.4, width_ratios = [1,1,(1+wspaces[1])/(1+wspaces[0])])
vulnerability_curve_axs = fig.add_subplot(gs_vulnerability[1:3,2])

k_dist_full = CWDist.conductance(psi_dist)

# -- Plot water potential with height --
height_axs.plot(psi_regrowth_extreme, np.linspace(0, 1, len(psi_regrowth_extreme)),
            linewidth = linewidth, label="Moderate VPD event", zorder = 1, c = 'blue')
height_axs.plot(psi_regrowth_impaired, np.linspace(0, 1, len(psi_regrowth_impaired)),
            linewidth = linewidth, label="Extreme VPD event" , zorder = 2, c = 'orange')


for i in range(n_slices):
    print("Plotting slice ", i)
    psi_index = indecies[i]

    # -- Plot the PLC curves --
    impaired_conductance = CWDist.conductance(psi_regrowth_extreme[psi_index])

    # Plot the vulnerability curve overlays
    conductance_axs[i].plot(psi_dist, k_dist_full, c='grey', alpha = 0.7, zorder = 0, linewidth = linewidth)
    conductance_axs[i].hlines(impaired_conductance, xmin = 0, xmax= psi_regrowth_extreme[psi_index],
                             colors='grey', alpha = 0.7, linewidth=linewidth, linestyle = "--")

    # Plot water potential lines for the extreme and impaired cases
    conductance_axs[i].vlines(psi_regrowth_extreme[psi_index], ymin = 0, ymax= max(k_dist_full),
                             colors='blue', linewidth=linewidth)
    conductance_axs[i].vlines(psi_regrowth_impaired[psi_index], ymin = 0, ymax= max(k_dist_full),
                             colors='orange', linewidth=linewidth)

    # Plot conductance points
    conductance_axs[i].scatter(psi_regrowth_extreme[psi_index], impaired_conductance,
                              s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)
    conductance_axs[i].scatter(psi_regrowth_impaired[psi_index], impaired_conductance,
                              s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

    # -- Plot height markers --
    height_axs.hlines(i/(n_slices-1), xmin = 0, xmax= -5, colors='grey', alpha = 0.7, zorder = 0, linewidth=linewidth)

plt.xlim(-4.5, 0)

# Format figure
# remove vertical spacing
plt.subplots_adjust(wspace=0.05)

height_axs.set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)
height_axs.set_ylabel("Fractional height along trunk ($-$)", wrap=True, **axis_txt)

conductance_axs[n_slices - 1].set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)

# Move the y-axis ticks to the right for the right plots
for i in range(n_slices):
    conductance_axs[i].yaxis.tick_right()

# Add single axis label to the right figures
plt.text(0.635, 0.5, "Hydraulic conductance ($mmol\\ m^{-2}\\ s^{-1}\\ MPa^{-1}$)", wrap=True, transform=plt.gcf().transFigure, rotation=270, va='center', ha='center', **axis_txt)

# Add lines to indicate relationship between the left and right plots
for i in range(n_slices):
    con1 = ConnectionPatch(xyA=(0, (n_slices - i - 1)/(n_slices-1)), xyB=(0, 0), coordsA="data", coordsB="axes fraction",
                          axesA=height_axs, axesB=conductance_axs[i], color="grey", alpha = 0.7, linewidth=linewidth)
    height_axs.add_artist(con1)

    con2 = ConnectionPatch(xyA=(0, (n_slices - i - 1) / (n_slices - 1)), xyB=(0, 1), coordsA="data",
                           coordsB="axes fraction",
                           axesA=height_axs, axesB=conductance_axs[i], color="grey", alpha=0.7, linewidth=linewidth)
    height_axs.add_artist(con2)


k_dist = CWDist.conductance(psi_dist)

matching_points_id = [i for i in range(0,len(k_regrowth_extreme), int(len(k_regrowth_extreme)/3))]

intercepts_psi_regrowth_extreme = psi_regrowth_extreme[matching_points_id]
intercepts_k_regrowth_extreme = k_regrowth_extreme[matching_points_id]

intercepts_psi_regrowth_impaired = psi_regrowth_impaired[matching_points_id]
intercepts_k_regrowth_impaired = k_regrowth_impaired[matching_points_id]

# plot vulnerability curves
# Unimpaired
vulnerability_curve_axs.plot(psi_dist, k_dist, linewidth = linewidth, c='grey', zorder = 0)
# Extreme
vulnerability_curve_axs.plot(psi_regrowth_extreme[:-1], k_regrowth_extreme, linewidth = linewidth, c='blue', zorder = 1)
# Impaired
vulnerability_curve_axs.plot(psi_regrowth_impaired[:-1], k_regrowth_impaired, linewidth = linewidth, c='orange', zorder = 1)

# Add equal height points
vulnerability_curve_axs.scatter(intercepts_psi_regrowth_extreme, intercepts_k_regrowth_extreme,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)
vulnerability_curve_axs.scatter(intercepts_psi_regrowth_impaired, intercepts_k_regrowth_impaired,
            s = 160, facecolor='none', edgecolors='grey', zorder = 3, linewidths=linewidth)

# Add horizontal impaired conductance lines
for i in range(4):
    vulnerability_curve_axs.plot([0, intercepts_psi_regrowth_extreme[i]], [intercepts_k_regrowth_extreme[i], intercepts_k_regrowth_extreme[i]],
             linewidth = linewidth, c='grey', zorder = 0, linestyle = "--")

vulnerability_curve_axs.yaxis.tick_right()
vulnerability_curve_axs.yaxis.set_label_position("right")
vulnerability_curve_axs.set_xlabel("Water potential ($MPa$)", wrap=True, **axis_txt)
#vulnerability_curve_axs.set_ylabel("Hydraulic conductance\n($mmol m^{-2} s^{-1} MPa^{-1}$)", wrap=False, rotation = 270, labelpad=10, **axis_txt)
plt.text(0.95, 0.5, "Hydraulic conductance\n($mmol\\ m^{-2}\\ s^{-1}\\ MPa^{-1}$)", wrap=True, transform=plt.gcf().transFigure, rotation=270, va='center', ha='center', **axis_txt)

# Update tick font properties
height_axs.tick_params(axis='both', **tick_text)
for i in range(n_slices):
    conductance_axs[i].tick_params(axis='both', **tick_text)
vulnerability_curve_axs.tick_params(axis='both', **tick_text)

# Label each plot
height_axs.text(0.01, 0.96, '(a)', transform=height_axs.transAxes, **axis_txt)
for i in range(n_slices):
    conductance_axs[i].text(0.01, 0.82, f'({chr(98+i)})', transform=conductance_axs[i].transAxes, **axis_txt)
vulnerability_curve_axs.text(0.01, 0.92, '(f)', transform=vulnerability_curve_axs.transAxes, **axis_txt)

#plt.subplots_adjust(wspace = [0.1, 0.4])
plt.savefig(f'{output_address}Whole_trunk_impairment_height_schematic_regrowth_impact.png', dpi = 300)
plt.close()