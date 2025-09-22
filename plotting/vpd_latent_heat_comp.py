import xarray
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

source_file = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_1999_2019_filled.csv"
source_file_2022 = "~/Desktop/JULES/data/Alice_Holt/data/alice_holt_met_data_2022.csv"

# Load the data
data = pd.read_csv(source_file)
data_2022 = pd.read_csv(source_file_2022)

print(data['VPD'].mean())
print(data_2022['VPD'].mean())

# Plot scatter plot of VPD and latent heat
plt.scatter(data['VPD'], data['LE'], s=1, c='blue', alpha=0.5)
plt.scatter(data_2022['VPD'], data_2022['LE'], s=1, c='red', alpha=0.5)
plt.xlabel('VPD (kPa)')
plt.ylabel('Latent Heat (W/m2)')
plt.show()