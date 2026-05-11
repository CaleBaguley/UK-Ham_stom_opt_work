from profit_optimisation_model.src.ProfitModels.preset_models import (
    build_profit_max_model, build_SOX_model)

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# Plot formatting options
figsize = (16, 9)
title_txt  = {'fontname': 'Helvetica Neue', 'fontsize': 32, 'fontweight': 'bold'}
axis_txt   = {'fontname': 'Helvetica Neue', 'fontsize': 25, 'fontweight': 'bold'}
legend_txt = {'fontsize': 20}
tick_text  = {'labelsize': 20}

linewidth = 4

# -- Plot profit models ------------------------------------------------------------

# - Setup stomatal optimisation models --
Spery_model = build_profit_max_model()
SOX_model = build_SOX_model()

# - Environmental parameters -
soil_water_potential = -0.5 # MPa
air_temperature = 298.15 # K
air_vapour_pressure_deficit = 1 # kPa
air_pressure = 101.9 # kPa
atmospheric_CO2_concentration = 419.0 # umol mol-1
inter_cellular_oxygen_concentration = 210.0 # umol mol-1
photosyntheticaly_active_radiation = 1000.0 # umol m-2 s-1

# - Calculate profit models --
N_sample_water_potentials = 1000

Sperry_profit_values, Sperry_carbon_gain, Sperry_hydraulic_costs, __, __, __, __, Sperry_water_potentials = \
    Spery_model.profit_as_a_function_of_leaf_water_potential(soil_water_potential,
                                                             air_temperature,
                                                             air_vapour_pressure_deficit,
                                                             air_pressure,
                                                             atmospheric_CO2_concentration,
                                                             inter_cellular_oxygen_concentration,
                                                             photosyntheticaly_active_radiation,
                                                             number_of_sample_points=N_sample_water_potentials)

SOX_profit_values, SOX_carbon_gain, SOX_hydraulic_costs, __, __, __, __, SOX_water_potentials = \
    SOX_model.profit_as_a_function_of_leaf_water_potential(soil_water_potential,
                                                           air_temperature,
                                                           air_vapour_pressure_deficit,
                                                           air_pressure,
                                                           atmospheric_CO2_concentration,
                                                           inter_cellular_oxygen_concentration,
                                                           photosyntheticaly_active_radiation,
                                                           number_of_sample_points=N_sample_water_potentials)

# -- Calculate optimal leaf water potentials --
Sperry_maximum_profit_id = np.nanargmax(Sperry_profit_values)
Sperry_optimal_leaf_water_potential = Sperry_water_potentials[Sperry_maximum_profit_id]

SOX_maximum_profit_id = np.nanargmax(SOX_profit_values)
SOX_optimal_leaf_water_potential = SOX_water_potentials[SOX_maximum_profit_id]

# - Plot profit models -
def plot_profit_models(Sperry_water_potentials,
                       Sperry_hydraulic_costs,
                       Sperry_carbon_gain,
                       Sperry_profit_values,
                       Sperry_optimal_leaf_water_potential,
                       SOX_water_potentials,
                       SOX_hydraulic_costs,
                       SOX_carbon_gain,
                       SOX_profit_values,
                       SOX_optimal_leaf_water_potential,
                       Sperry_cost_alpha = 1.,
                       Sperry_gain_alpha = 1.,
                       Sperry_profit_alpha = 1.,
                       Sperry_optimal_alpha = 1.,
                       file_name = "../Plots/Schematics/Stom_opt_models.png"):
    fig, axs = plt.subplots(1, 2, figsize=(16,6), sharex = True, sharey=True)

    # Plot Sperry model
    axs[0].plot(Sperry_water_potentials, Sperry_hydraulic_costs,
                label = "Hydraulic cost",
                linewidth = linewidth,
                alpha = Sperry_cost_alpha)
    axs[0].plot(Sperry_water_potentials, Sperry_carbon_gain,
                label = "Carbon gain",
                linewidth = linewidth,
                alpha = Sperry_gain_alpha)
    axs[0].plot(Sperry_water_potentials, Sperry_profit_values,
                label = "Profit",
                linewidth = linewidth,
                alpha = Sperry_profit_alpha)
    axs[0].plot([Sperry_optimal_leaf_water_potential, Sperry_optimal_leaf_water_potential], [0,1],
                linestyle='--',
                label = "maximum profit",
                linewidth = linewidth,
                alpha = Sperry_optimal_alpha)

    # Plot SOX model
    axs[1].plot(SOX_water_potentials, SOX_hydraulic_costs,
                label = "Hydraulic cost",
                linewidth = linewidth,
                alpha = Sperry_cost_alpha)
    axs[1].plot(SOX_water_potentials, SOX_carbon_gain/np.max(SOX_carbon_gain),
                label = "Carbon gain",
                linewidth = linewidth,
                alpha = Sperry_gain_alpha)
    axs[1].plot(SOX_water_potentials, SOX_profit_values/np.max(SOX_carbon_gain),
                label = "Profit",
                linewidth = linewidth,
                alpha = Sperry_profit_alpha)
    axs[1].plot([SOX_optimal_leaf_water_potential, SOX_optimal_leaf_water_potential], [0,1],
                linestyle='--',
                label = "maximum profit",
                linewidth = linewidth,
                alpha = Sperry_optimal_alpha)

    # - Format figure -
    fig.subplots_adjust(wspace=0)
    #axs[0].set_ylabel("Normalised values", wrap=True, **axis_txt)
    #axs[0].set_xlabel("Leaf water potential (MPa)", wrap=True, **axis_txt)
    #axs[1].set_xlabel("Leaf water potential (MPa)", wrap=True, **axis_txt)

    axs[0].set_title("Sperry model", wrap=True, **axis_txt)
    axs[1].set_title("SOX model", wrap=True, **axis_txt)

    axs[0].legend()
    axs[1].legend()

    axs[0].tick_params(**tick_text)
    axs[1].tick_params(**tick_text)

    plt.savefig(file_name)
    plt.close()

def plot_profit_model(water_potentials,
                      hydraulic_costs,
                      carbon_gain,
                      profit_values,
                      optimal_leaf_water_potential,
                      cost_alpha = 1.,
                      gain_alpha = 1.,
                      profit_alpha = 1.,
                      optimal_alpha = 1.,
                      file_name = "../Plots/Schematics/Stom_opt_model.png"):

    inch = 2.54
    fig, axs = plt.subplots(1, 1, figsize=(27/inch, 16/inch), sharex=True, sharey=True)

    # Plot Sperry model
    axs.plot(water_potentials, hydraulic_costs,
                label="Hydraulic cost",
                linewidth=linewidth,
                alpha=cost_alpha)
    axs.plot(water_potentials, carbon_gain,
                label="Carbon gain",
                linewidth=linewidth,
                alpha=gain_alpha)
    axs.plot(water_potentials, profit_values,
                label="Profit",
                linewidth=linewidth,
                alpha=profit_alpha)
    axs.plot([optimal_leaf_water_potential, optimal_leaf_water_potential], [0, 1],
                linestyle='--',
                label="maximum profit",
                linewidth=linewidth,
                alpha=optimal_alpha)

    # - Format figure -
    fig.subplots_adjust(wspace=0)

    axs.set_ylabel("Normalised values", wrap=True, **axis_txt)
    axs.set_xlabel("Leaf water potential (MPa)", wrap=True, **axis_txt)

    #axs.set_title("Sperry model", wrap=True, **axis_txt)

    axs.legend(ncol=2, loc="upper left", frameon=False,
               **legend_txt, bbox_to_anchor=(0.0, 1.3))

    plt.subplots_adjust(left=0.10, right=0.95, top=0.80, bottom=0.15)

    axs.tick_params(**tick_text)

    plt.savefig(file_name)
    plt.close()

# Gain plot
alpha = 0.2

plot_profit_models(Sperry_water_potentials,
                   Sperry_hydraulic_costs,
                   Sperry_carbon_gain,
                   Sperry_profit_values,
                   Sperry_optimal_leaf_water_potential,
                   SOX_water_potentials,
                   SOX_hydraulic_costs,
                   SOX_carbon_gain,
                   SOX_profit_values,
                   SOX_optimal_leaf_water_potential,
                   Sperry_cost_alpha = alpha,
                   Sperry_gain_alpha = 1.,
                   Sperry_profit_alpha = alpha,
                   Sperry_optimal_alpha = alpha,
                   file_name = "../Plots/schematics/Stom_opt_gain.png")

# Cost plot
plot_profit_models(Sperry_water_potentials,
                   Sperry_hydraulic_costs,
                   Sperry_carbon_gain,
                   Sperry_profit_values,
                   Sperry_optimal_leaf_water_potential,
                   SOX_water_potentials,
                   SOX_hydraulic_costs,
                   SOX_carbon_gain,
                   SOX_profit_values,
                   SOX_optimal_leaf_water_potential,
                   Sperry_cost_alpha = 1.,
                   Sperry_gain_alpha = alpha,
                   Sperry_profit_alpha = alpha,
                   Sperry_optimal_alpha = alpha,
                   file_name = "../Plots/schematics/Stom_opt_cost.png")

# Profit plot
plot_profit_models(Sperry_water_potentials,
                   Sperry_hydraulic_costs,
                   Sperry_carbon_gain,
                   Sperry_profit_values,
                   Sperry_optimal_leaf_water_potential,
                   SOX_water_potentials,
                   SOX_hydraulic_costs,
                   SOX_carbon_gain,
                   SOX_profit_values,
                   SOX_optimal_leaf_water_potential,
                   Sperry_cost_alpha = alpha,
                   Sperry_gain_alpha = alpha,
                   Sperry_profit_alpha = 1.,
                   Sperry_optimal_alpha = 1.,
                   file_name = "../Plots/schematics/Stom_opt_profit.png")

# Full plot
plot_profit_models(Sperry_water_potentials,
                   Sperry_hydraulic_costs,
                   Sperry_carbon_gain,
                   Sperry_profit_values,
                   Sperry_optimal_leaf_water_potential,
                   SOX_water_potentials,
                   SOX_hydraulic_costs,
                   SOX_carbon_gain,
                   SOX_profit_values,
                   SOX_optimal_leaf_water_potential)

# Plot just the Sperry model
plot_profit_model(Sperry_water_potentials,
                  Sperry_hydraulic_costs,
                  Sperry_carbon_gain,
                  Sperry_profit_values,
                  Sperry_optimal_leaf_water_potential,
                  cost_alpha = 1.,
                  gain_alpha = 1.,
                  profit_alpha = 1.,
                  optimal_alpha = 1.,
                  file_name = "../Plots/schematics/Sperry_model.png")