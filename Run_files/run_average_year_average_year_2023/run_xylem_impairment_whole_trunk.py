from Calibration.Namelist_management.Duplicate import duplicate
from Calibration.Namelist_management.Edit_variable import edit_variable
from Calibration.Namelist_management.Read import read_variable
from Calibration.Run_JULES.Run_JULES import run_JULES
import os
import numpy as np
import sys
import re

# -- Variables -- #
# namelist folder
namelist_folder = "../../namelists/namelists_xylem_impairment_whole_trunk/"
alternative_namelist_file_addresses = ["../../namelists/two_average_years_and_2023/initial_conditions_xylem_impairment_whole_trunk.nml",
                                       "../../namelists/two_average_years_and_2023/output_xylem_impairment_whole_trunk.nml",
                                       "../../namelists/two_average_years_and_2023/timesteps.nml",
                                       "../../namelists/two_average_years_and_2023/prescribed_data.nml",
                                       "../../namelists/two_average_years_and_2023/drive.nml"]
alternative_namelist_file_names = ["initial_conditions.nml",
                                   "output.nml",
                                   "timesteps.nml",
                                   "prescribed_data.nml",
                                   "drive.nml"]

# JULES executable address
JULES_executable_address = "/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe"

# Forcing data files folder
forcing_data_folder = "/Users/jb14389/Desktop/UK-Ham_JULES_emulator/data/met/sequences_fixed/average_year_average_year_2023/"
lai_data_folder = "/Users/jb14389/Desktop/UK-Ham_JULES_emulator/data/lai/sequences_dlog/average_year_average_year_2023/"

forcing_data_files = [f for f in os.listdir(forcing_data_folder) if f.endswith(".nc")]
forcing_data_files = np.sort(forcing_data_files)

lai_data_files = [f for f in os.listdir(lai_data_folder) if f.endswith(".nc")]
lai_data_files = np.sort(lai_data_files)

if(len(forcing_data_files) != len(lai_data_files)):
    print("Error: Number of forcing data files and lai data files do not match.")
    print("Forcing data files: ", len(forcing_data_files))
    print("LAI data files: ", len(lai_data_files))
    sys.exit(1)

# Read years from the forcing data file name: Format UK-Ham_seq_2012_2022_2023.nc
run_years = [ re.findall(r'\d+',f) for f in forcing_data_files]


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
    print(f"Running JULES for years: {years[0]}, {years[1]}, {years[2]}")

    # Change the input data file
    print(f"Changing input data file to: {forcing_data_folder}{forcing_data_files[i]}")
    edit_variable("tmp/drive.nml",
                  "jules_drive",
                  "file",
                  f"'{forcing_data_folder}{forcing_data_files[i]}'",
                  verbose=True)

    # Change the input lai file
    print(f"Changing input lai file to: {lai_data_folder}{lai_data_files[i]}")
    edit_variable("tmp/drive.nml",
                  "jules_prescribed",
                  "file",
                  f"'{lai_data_folder}{lai_data_files[i]}'",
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