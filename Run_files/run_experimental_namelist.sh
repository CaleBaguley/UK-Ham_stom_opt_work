#!/bin/bash

# -- Setup --
# Save current directory
original_directory=$(pwd)

# Change to directory with namelists
cd ../namelists/namelists_experimental || exit

# -- Run JULES --
#/Users/jb14389/Desktop/JULES/src/V7.0/V7.4_source/build/bin/jules.exe
#/Users/jb14389/Desktop/JULES/src/V7.0/StomatalOptimisationDev/build/bin/jules.exe || exit
/Users/jb14389/Desktop/JULES/src/V7.0/Xylem_imparement/build/bin/jules.exe || exit

# -- Clean up --
# Get list of dump files
dump_files=$(ls -t ../../outputs/experimental_run/latest_run/*.dump.*)
# Get the dump file with the latest date
# Timing wise the dump file for the end of the simulation should be the last one made.
latest_dump=$(echo "$dump_files" | head -n 1)
# Rename the dump file
# Get the run name by splitting the dump file name by '.dump' and get the first part
run_name=$(echo "$latest_dump" | awk -F '.dump' '{print $1}')
mv "$latest_dump" "${run_name}_end_state.nc"

# Remove all other dump files
rm ../../outputs/experimental_run/latest_run/*.dump.*

# Return to original directory
cd "$original_directory" || exit
