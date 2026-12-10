from Calibration.Namelist_management.Duplicate import duplicate
from Calibration.Namelist_management.Edit_variable import edit_variable
from Calibration.Namelist_management.Read import read_variable
from Calibration.Run_JULES.Run_JULES import run_JULES
import os
import numpy as np
from xarray import open_dataset
from time import time
import copy as cp

# -- Variables -- #
keep_run_files = False
keep_run_output_files = True

# Master namelist folder
namelist_folder = "../../namelists/namelists_xylem_impairment_kmax/"

# Namelist variable information
namelist_file = ['pft_params.nml', 'pft_params.nml', 'pft_params.nml']
namelist = ['jules_pftparm', 'jules_pftparm', 'jules_pftparm']
variable_name = ['ximpair_leaf_weight_io', 'ximpair_new_kmax_weight_io', 'ximpair_threshold_fraction_io']

# Variable_values
leaf_weight = np.linspace(0., 1., 11, endpoint=True)
kmax_weight = np.linspace(0., 1., 11, endpoint=True)
threshold_fraction = np.linspace(0., 0.1, 11, endpoint=True)

# JULES executable address
JULES_executable_address = "/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe"

# Run id format
run_id = "run_sensitivity_kmax_weight_"

# Output csv file name
output_csv = "output_sensitivity_kmax_weight.csv"


# -- Setup -- #
# Setup array of variable values to test
variable_values = []
for i in range(len(leaf_weight)):
    for j in range(len(kmax_weight)):
        for k in range(len(threshold_fraction)):
            variable_values.append([leaf_weight[i], kmax_weight[j], threshold_fraction[k]])

# Setup tmp namelist folder
tmp_namelist_folder = duplicate(namelist_folder,
                                "tmp/",
                                overwrite=True,
                                verbose=True)

# Change specific namelist files
files_to_change = [f for f in os.listdir("../../namelists/sensitivity_kmax/") if f.endswith(".nml")]
for i, file in enumerate(files_to_change):
    print("Changing file: ", file)
    os.system("cp " + "../../namelists/sensitivity_kmax/" + file + " tmp/" + file)

# Read the output address
output_address = read_variable("tmp/output.nml",
                               "jules_output",
                               "output_dir")[1:-1]

# Read the output profile name
output_profile = read_variable("tmp/output.nml",
                               "jules_output_profile",
                               "profile_name")[1:-1]

# Setup output csv file
if os.path.exists(output_address + "/" + output_csv):
    os.remove(output_address + "/" + output_csv)
with open(output_address + "/" + output_csv, "w") as file:
    file.write("run_id, leaf_weight, kmax_weight, k_threshold, maximum PLC (%), final PLC (%), run_time (s)\n")

# -- Run JULES -- #
# loop over variable value combinations
for i, values in enumerate(variable_values):
    print(f"Running JULES for variable values: {values}")

    # Change the variable values
    for j, file in enumerate(namelist_file):
        edit_variable("tmp/" + file,
                      namelist[j],
                      variable_name[j],
                      f"{values[j]}")

    # Change the run id
    current_run_id = cp.copy(run_id)
    for current in values:
        current_run_id += f"_{current:.3f}"

    edit_variable("tmp/output.nml",
                  "jules_output",
                  "run_id",
                  f"'{current_run_id}'")

    # Run JULES
    run_time = time()
    '''run_JULES(JULES_executable_address,
              "tmp/",
              terminal_output_address=f"{output_address}/{current_run_id}.out")'''
    run_JULES(JULES_executable_address,
              "tmp/")
    run_time = time() - run_time

    # Open the output file and read last plc value
    print(f"Reading output file: {output_address}/{current_run_id}.{output_profile}.nc")
    run_data = open_dataset(output_address + "/" + current_run_id + "." + output_profile + ".nc")

    # Read the maximum PLC for the first pft
    maximum_plc = max(run_data["PLC_pft"].isel(pft = 0).values.flatten())
    initial_kmax = run_data["impaired_kmax_pft"].isel(pft = 0).values.flatten()[0]
    final_kmax = run_data["impaired_kmax_pft"].isel(pft = 0).values.flatten()[-1]
    final_plc = 100 * (1 - final_kmax/initial_kmax)

    # Save to csv
    print(f"Saving to csv: {current_run_id}, {values[0]}, {values[1]}, {values[0]}, {maximum_plc}, {final_plc}, {run_time}")
    with open(output_address + "/" + output_csv, "a") as file:
        file.write(f"{current_run_id}, {values[0]}, {values[1]}, {values[2]}, {maximum_plc}, {final_plc}, {run_time}\n")

    # Clean dump, output and results files
    print(f"Cleaning up files")

    os.system(f"rm {output_address}/*.dump.*")

    if not keep_run_files:
        os.system(f"rm {output_address}/{current_run_id}.{output_profile}.nc")

    if not keep_run_output_files:
        os.system(f"rm {output_address}/{current_run_id}.out")

# -- Clean up -- #
# Remove the tmp folder
print("Removing tmp folder")
os.system("rm -r tmp")
