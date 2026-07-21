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
keep_run_files = True
keep_run_output_files = True

# Master namelist folder
namelist_folder = "../../namelists/namelists_profit_max/"

# Namelist variable information
namelist_file = ['pft_params.nml']
namelist = ['jules_pftparm']
variable_name = ['root_psi_crit_io']

# Variable_values
dry_soil_values = [[f'-{i:.2}e6'] for i in np.linspace(0.5,6,8, endpoint=True)]
dry_soil_values = [['-1.0']] + dry_soil_values

# JULES executable address
JULES_executable_address = "/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe"

# Run id format
run_id = "run_sensitivity_dry_soil"

# Output csv file name
output_csv = "output_sensetivity_dry_soil.csv"

# Output folder
output_folder = "../../namelists/sensitivity_dry_soil/"


# -- Setup -- #
# Setup tmp namelist folder
tmp_namelist_folder = duplicate(namelist_folder,
                                "tmp/",
                                overwrite=True,
                                verbose=True)

# Change specific namelist files
files_to_change = [f for f in os.listdir(output_folder) if f.endswith(".nml")]
for i, file in enumerate(files_to_change):
    print("Changing file: ", file)
    os.system("cp " + output_folder + file + " tmp/" + file)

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
elif not os.path.exists(output_address + "/"):
    os.mkdir(output_address + "/")
with open(output_address + "/" + output_csv, "w") as file:
    file.write("run_id, dry soil matching point (Pa), plc (%), run_time (s)\n")

# -- Run JULES -- #
# loop over variable value combinations
print(dry_soil_values)
for i, values in enumerate(dry_soil_values):
    print(f"Running JULES for variable values: {values}")

    # Change the variable values
    for j, file in enumerate(namelist_file):
        edit_variable("tmp/" + file,
                      namelist[j],
                      variable_name[j],
                      f"5*{values[j]}")

    # Change the run id
    current_run_id = cp.copy(run_id)
    for current in values:
        current_run_id += f"_{current}"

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

    # Read the last plc value for pft = 1
    plc = max(run_data["PLC_pft"].isel(pft = 0).values.flatten())

    # Save to csv
    print(f"Saving to csv: {current_run_id}, {values[0]}, {plc}, {run_time}")
    with open(output_address + "/" + output_csv, "a") as file:
        file.write(f"{current_run_id}, {values[0]}, {plc}, {run_time}\n")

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
