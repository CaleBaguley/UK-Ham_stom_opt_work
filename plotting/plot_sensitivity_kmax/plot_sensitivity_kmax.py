import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -- Parameters --

# Source file
source_file = '../../outputs/sensitivity_kmax/latest_run/output_sensitivity_kmax_weight.csv'

# -- Setup --
# Load data from file
sensitivity_data = pd.read_csv(source_file)

# Get input parameter values
leaf_weight = np.unique(sensitivity_data[' leaf_weight'].values)
kmax_weight = np.unique(sensitivity_data[' kmax_weight'].values)

# Indices for each weight type to plot when plotting PLC as a function of the other weight
num_to_plot = 4
leaf_weight_select_indices = [int(i*(len(leaf_weight)-1)/num_to_plot) for i in range(0,num_to_plot+1)]
kmax_weight_select_indices = [int(i*(len(leaf_weight)-1)/num_to_plot) for i in range(0,num_to_plot+1)]

# Reshape PLC array to 2d
PLC_array = sensitivity_data[' plc (%)'].values
PLC_array = PLC_array.reshape([len(leaf_weight), len(kmax_weight)])

# -- Plot --

# Plot PLC as a function of leaf weight
for i in kmax_weight_select_indices:
    plt.plot(leaf_weight, PLC_array[i], label = f"{kmax_weight[i]:.2f}")

plt.legend()
plt.xlabel('Leaf conductance weight')
plt.ylabel('Percentage loss of conductance')
plt.show()

# Plot PLC as a function of leaf weight
for i in leaf_weight_select_indices:
    plt.plot(kmax_weight, PLC_array[:,i], label = f"{leaf_weight[i]:.2f}")

plt.legend()
plt.xlabel('Kmax weight')
plt.ylabel('Percentage loss of conductance')
plt.show()