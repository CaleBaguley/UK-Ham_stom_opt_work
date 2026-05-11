# This code is used to check if the transpiration rate output by jules matches that calculated
# in the stomatal optimisation mode.

from xarray import open_dataset
import matplotlib.pyplot as plt

JULES_output_files = ["../outputs/stom_opt_profit_max/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                      "../outputs/stom_opt_sox/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                      ]

# Load the JULES output files
JULES_output_data = []
for file in JULES_output_files:
    current_array = open_dataset(file)
    current_array = current_array.squeeze(dim=["x", "y"], drop=True)
    JULES_output_data.append(current_array)

for j, current in enumerate(JULES_output_data):
    print(f"File: {JULES_output_files[j]}")
    for i, key in enumerate(current.keys()):
        print(f"{i}:", key)

print(JULES_output_data[0]["TVeg"])
print(JULES_output_data[0]["TVeg"].shape)

print(JULES_output_data[0]["som_transpiration_pft"])
print(JULES_output_data[0]["som_transpiration_pft"].shape)

for i, current in enumerate(JULES_output_data):
    plt.plot(current['time'], current["TVeg"], label = "TVeg")
    plt.plot(current['time'], current["som_transpiration_pft"][:,0], label = "som_transpiration_pft")
    plt.legend()
    plt.show()

    plt.plot(current['time'], current["TVeg"]/current["som_transpiration_pft"][:,0])
    plt.show()