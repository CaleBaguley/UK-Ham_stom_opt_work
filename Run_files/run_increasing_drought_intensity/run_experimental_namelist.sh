#!/bin/bash

# -- Setup --
# Copy namelist into tmp directory
cp -r ../../namelists/namelists_experimental tmp || exit

# Change relevant files to set it to run over the 5 year drought period
cp ../../namelists/increasing_drought_intensity_namelists/drive.nml tmp/drive.nml || exit
cp ../../namelists/increasing_drought_intensity_namelists/prescribed_data.nml tmp/prescribed_data.nml || exit
cp ../../namelists/increasing_drought_intensity_namelists/timesteps.nml tmp/timesteps.nml || exit

# Change the output file
cp ../../namelists/increasing_drought_intensity_namelists/output_experimental.nml tmp/output.nml || exit

# Change the initial conditions file
cp ../../namelists/increasing_drought_intensity_namelists/initial_conditions_experimental.nml tmp/initial_conditions.nml || exit

# Change to directory with namelists
cd tmp/ || exit

# -- Run JULES --
#/Users/jb14389/Desktop/JULES/src/V7.0/V7.4_source/build/bin/jules.exe
/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe || exit

# -- Clean up --
# Get list of dump files
dump_files=$(ls -t ../../../outputs/increasing_drought_intensity_outputs/experimental_run/latest_run/*.dump.*)
# Get the dump file with the latest date
# Timing wise the dump file for the end of the simulation should be the last one made.
latest_dump=$(echo "$dump_files" | head -n 1)
# Rename the dump file
# Get the run name by splitting the dump file name by '.dump' and get the first part
run_name=$(echo "$latest_dump" | awk -F '.dump' '{print $1}')
mv "$latest_dump" "${run_name}_end_state.nc"

# Remove all other dump files
rm ../../../outputs/increasing_drought_intensity_outputs/experimental_run/latest_run/*.dump.* || echo "No dump files to remove"

# Return to original directory
cd ../ || exit

# remove the tmp directory
rm -r tmp
