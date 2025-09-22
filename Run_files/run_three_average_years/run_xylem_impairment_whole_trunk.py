from Calibration.Namelist_management.Duplicate import duplicate
from Calibration.Namelist_management.Edit_variable import edit_variable
from Calibration.Namelist_management.Read import read_variable
from Calibration.Run_JULES.Run_JULES import run_JULES
import os
import numpy as np
import sys

# input override existing runs
override_existing_runs = False

# Read input arguments
sys.argv = [arg.lower() for arg in sys.argv]  # Convert all arguments to lowercase
if "-override_existing" in sys.argv:
    override_existing_runs = True
    print("Overriding existing runs.")

# -- Variables -- #
# namelist folder
namelist_folder = "../../namelists/namelists_xylem_impairment_whole_trunk/"
alternative_namelist_file_addresses = ["../../namelists/three_average_years/initial_conditions_xylem_impairment_whole_trunk.nml",
                                       "../../namelists/three_average_years/output_xylem_impairment_whole_trunk.nml",
                                       "../../namelists/three_average_years/timesteps.nml",
                                       "../../namelists/three_average_years/prescribed_data.nml",
                                       "../../namelists/three_average_years/drive.nml"]
alternative_namelist_file_names = ["initial_conditions.nml",
                                   "output.nml",
                                   "timesteps.nml",
                                   "prescribed_data.nml",
                                   "drive.nml"]

# JULES executable address
JULES_executable_address = "/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe"

# Forcing data files folder
forcing_data_folder = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/three_average_years/"

forcing_data_files = [f for f in os.listdir(forcing_data_folder) if f.endswith(".nc")]

forcing_data_files = np.sort(forcing_data_files)

run_years = [[int(f.split("_")[-4]), int(f.split("_")[-3]), int(f.split("_")[-2])] for f in forcing_data_files]

# -- Setup -- #
# Setup tmp namelist folder
tmp_namelist_folder = duplicate(namelist_folder,
                                "tmp/",
                                overwrite=True,
                                verbose=True)

# Change specific namelist files
for i, file_adress in enumerate(alternative_namelist_file_addresses):
    print("Copying file: ", file_adress)
    print("cp " + file_adress + " tmp/" + alternative_namelist_file_names[i])
    os.system("cp " + file_adress + " tmp/" + alternative_namelist_file_names[i])

# Get the output address
output_address = read_variable("tmp/output.nml",
                               "jules_output",
                               "output_dir")
# Remove the quotes
output_address = output_address.replace("'", "")

# -- Run JULES -- #
# loop over normal years
for i, years in enumerate(run_years):

    # Check if the run already exists
    if not override_existing_runs:
        if os.path.exists(f"{output_address}/local_UK-Ham_fluxne_{years[0]}_{years[1]}_{years[2]}.UK-Ham.nc"):
            print(f"Run for years {years[0]}, {years[1]}, {years[2]} already exists. Skipping.")
            continue

    print(f"Running JULES for years: {years[0]}, {years[1]}, {years[2]}")

    # Change the input data file
    print(f"Changing input data file to: {forcing_data_folder}{forcing_data_files[i]}")
    edit_variable("tmp/drive.nml",
                  "jules_drive",
                  "file",
                  f"'{forcing_data_folder}{forcing_data_files[i]}'",
                  verbose=True)

    # output file
    edit_variable("tmp/output.nml",
                  "jules_output",
                  "run_id",
                  f"'local_UK-Ham_fluxne_{years[0]}_{years[1]}_{years[2]}'",
                  verbose=True)

    # run JULES
    run_JULES(JULES_executable_address,
              "tmp/")  # ,
    # terminal_output_address=f"{output_address}/2022_plus_{year}_run.out")

    # Remove any dump files from output folder
    os.system(f"rm {output_address}/*.dump.*")

# -- Clean up -- #
# Remove the tmp folder
os.system("rm -r tmp")

# Remove any dump files from output folder if they exist
if(any('.dump.' in f for f in os.listdir(output_address))):
    print(f"Removing dump files from output address: {output_address}")
    os.system(f"rm {output_address}/*.dump.*")