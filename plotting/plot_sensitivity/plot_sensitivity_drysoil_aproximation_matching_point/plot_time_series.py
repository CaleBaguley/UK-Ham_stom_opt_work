from JULES_Plotting_and_Analysis.src.plotting.plot_flux_results import plot_flux_data
from JULES_Plotting_and_Analysis.src.load_jules_output_file import open_dataset
import pandas as pd
import copy as cp
import matplotlib.pyplot as plt
import os
import matplotlib.colors as mcolors

source_folder = "../../../outputs/sensitivity_dry_soil/latest_run/"
observation_file_2022 = "~/Desktop/JULES/data/Alice_Holt/data/2022_Observed_LE_GPP.csv"

smoothing = 4

data_colours = list(mcolors.XKCD_COLORS)

# -- Load run metadata csv --
run_metadata_file = [f for f in os.listdir(source_folder) if f.endswith(".csv")]
if len(run_metadata_file) > 1:
    print(f"ERROR: expected only one csv file in {source_folder}")
    exit()
run_metadata = pd.read_csv(source_folder + run_metadata_file[0])
print(run_metadata)

# -- Setup variables for plotting
labels = []
stress_indicator = []
for i in range(len(run_metadata)):
    labels.append(f"matching point = {run_metadata[' dry soil matching point (Pa)'][i]*1e-6:.2} (MPa)")
    stress_indicator.append('wp')

# -- Load run files --
# get runfiles from meta data
run_files = []

for i in range(len(run_metadata)):
    run_files.append(f"{run_metadata['run_id'][i]}.UK-Ham.nc")
print(run_files)

# load files
JULES_output_data = []
for i, file_name in enumerate(run_files):
    tmp_data = open_dataset(source_folder + file_name)
    JULES_output_data.append(cp.deepcopy(tmp_data))
    tmp_data.close()

# load observation files
observation_data_2022 = pd.read_csv(observation_file_2022)

observation_data_2022 = observation_data_2022.rename(columns={"time": "DateTime"})

observation_data_2022 = observation_data_2022[["DateTime", "LE", "GPP"]]

observation_data_2022['time'] = pd.to_datetime(observation_data_2022['DateTime'])

observation_data_2022 = observation_data_2022.set_index('time')

observation_data_2022 = observation_data_2022[observation_data_2022.index.year == 2022]

observation_data_2022 = observation_data_2022.to_xarray()

# -- Clean files --
# Get the first pft from the JULES output data
for i in range(len(JULES_output_data)):
    JULES_output_data[i] = JULES_output_data[i].sel(pft=0)

# Plot the flux data
print("Plotting flux data...")
fig, axs = plot_flux_data(JULES_output_data,
                          observation_data_2022,
                          labels,
                          title="UK-Ham",
                          smoothing=smoothing,
                          smoothing_type='mean',
                          data_colours=data_colours,
                          observation_colours="black",
                          stress_indicator=stress_indicator,
                          gpp_key="GPP",
                          latent_heat_key="Qle",
                          beta_key = "fsmc_gb",
                          observation_gpp_key = "GPP",
                          observation_latent_heat_key = "LE",
                          observation_line_style = "-.",
                          observation_line_width = 3.)

plt.savefig('../../plots/sensitivity/drysoil_approximation_time_series.png')
plt.close()