import pandas as pd
import matplotlib.pyplot as plt
import sys
from input_handeling import run_input_handeling


# Handle input arguments
JULES_output_files, labels, data_colours = run_input_handeling(sys.argv)

# Year and quarterly data
yearly_data = pd.read_csv("yearly_evaluation_results.csv")
quarterly_data = pd.read_csv("quarterly_evaluation_results.csv")


yearly_data['time'] = yearly_data['year']
quarterly_data['time'] = quarterly_data['year'] + quarterly_data['quarter']/4

# -- Plot the deviation data -----------------------------------------------------
def plot_deviation_data(data, run_labels, variable_name, title, file_name):
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

    for i in range(0, len(labels)):
        axs[0].plot(data['time'], data[f"{run_labels[i]}_{variable_name}_RMSE"],
                    color=data_colours[i], label=run_labels[i], linewidth=2,
                    marker='o', markersize=7)
        axs[1].plot(data['time'], data[f"{run_labels[i]}_{variable_name}_r"],
                    color=data_colours[i], label=run_labels[i], linewidth=2,
                    marker='o', markersize=7)
        axs[2].plot(data['time'], data[f"{run_labels[i]}_{variable_name}_r_p_value"],
                    color=data_colours[i], label=run_labels[i], linewidth=2,
                    marker='o', markersize=7)
        axs[3].plot(data['time'], data[f"{run_labels[i]}_{variable_name}_r2"],
                    color=data_colours[i], label=run_labels[i], linewidth=2,
                    marker='o', markersize=7)

    # Format figure
    plt.subplots_adjust(hspace = 0.)

    axs[0].set_title(title, fontsize=20)

    axs[1].set_xlabel("Year", fontsize=15)

    axs[0].set_ylabel("Root mean\nsquare error", fontsize=15)
    axs[1].set_ylabel("Pearson\ncoefficient", fontsize=15)
    axs[2].set_ylabel("Pearson\ncoefficient\nP value", fontsize=15)
    axs[3].set_ylabel("R squared", fontsize=15)

    # Set the y-axis limit for the R2 plot
    xlim = axs[3].get_xlim()
    axs[3].axline((0, 0), slope=0, color='black', linestyle='--')
    axs[3].set_xlim(xlim)
    ylim = axs[3].get_ylim()
    ylim = (max(ylim[0], -4), 1)
    axs[3].set_ylim(ylim)

    axs[0].legend(loc = 'upper left', fontsize=12)
    plt.savefig(f"plots/{file_name}.png")
    plt.close()

# -- Plot the yearly GPP data -----------------------------------------------------
plot_deviation_data(yearly_data,
                    labels,
                    "GPP",
                    "Alice Holt Yearly GPP prediction evaluation",
                    "Alice_Holt_Yearly_GPP_prediction_evaluation")


# -- Plot the yearly LE data  -----------------------------------------------------
plot_deviation_data(yearly_data,
                    labels,
                    "LE",
                    "Alice Holt Yearly LE prediction evaluation",
                    "Alice_Holt_Yearly_LE_prediction_evaluation")


# -- Plot the quarterly GPP data -----------------------------------------------------
plot_deviation_data(quarterly_data,
                    labels,
                    "GPP",
                    "Alice Holt Quarterly GPP prediction evaluation",
                    "Alice_Holt_Quarterly_GPP_prediction_evaluation")

# -- Plot the quarterly LE data  -----------------------------------------------------
plot_deviation_data(quarterly_data,
                    labels,
                    "LE",
                    "Alice Holt Quarterly LE prediction evaluation",
                    "Alice_Holt_Quarterly_LE_prediction_evaluation")