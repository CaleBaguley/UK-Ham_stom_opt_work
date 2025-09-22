from Calibration.Namelist_management.Duplicate import duplicate
from Calibration.Namelist_management.Edit_variable import edit_variable
from Calibration.Namelist_management.Read import read_variable
from Calibration.Run_JULES.Run_JULES import run_JULES
import os
import numpy as np

# -- Variables -- #
# namelist folder
namelist_folder = "../../namelists/namelists_xylem_impairment_whole_trunk/"
alternative_namelist_file_addresses = ["../../namelists/two_average_years/initial_conditions_xylem_impairment_whole_trunk.nml",
                                       "../../namelists/two_average_years/output_xylem_impairment_whole_trunk.nml",
                                       "../../namelists/two_average_years/timesteps.nml",
                                       "../../namelists/two_average_years/prescribed_data.nml",
                                       "../../namelists/two_average_years/drive.nml"]
alternative_namelist_file_names = ["initial_conditions.nml",
                                   "output.nml",
                                   "timesteps.nml",
                                   "prescribed_data.nml",
                                   "drive.nml"]

# JULES executable address
JULES_executable_address = "/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe"

# Forcing data files folder
forcing_data_folder = "/Users/jb14389/Desktop/JULES/data/Example met data/Alice_Holt/data/two_average_years/"

forcing_data_files = [f for f in os.listdir(forcing_data_folder) if f.endswith(".nc")]

forcing_data_files = np.sort(forcing_data_files)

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
for i, file in enumerate(forcing_data_files):
    year_1 = int(file.split("_")[-2])
    year_2 = int(file.split("_")[-4])

    print(f"Running JULES for years: {year_1} + {year_2}")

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
                  f"'local_UK-Ham_fluxne_{year_1}_{year_2}'",
                  verbose=True)

    # run JULES
    run_JULES(JULES_executable_address,
              "tmp/")  # ,
    # terminal_output_address=f"{output_address}/2022_plus_{year}_run.out")

# -- Clean up -- #
# Remove the tmp folder
os.system("rm -r tmp")

# Remove any dump files from output folder
os.system(f"rm {output_address}/*.dump.*")