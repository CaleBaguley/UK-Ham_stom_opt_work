#!/bin/bash

overwrite=""

# Handle input commands
if [[ $# -gt 0 ]]; then
  # loop through all arguments
  for arg in "$@"; do
    if [[ $arg == "-override_existing" ]]; then
      echo "Overwriting any existing run results"
      overwrite="-override_existing"
    else
      echo "Invalid argument passed to script: $arg"
      echo "Valid argument is: -override_existing"
      exit 1
    fi
  done
fi

me="$(basename "$(test -L "$0" && readlink "$0" || echo "$0")")"
echo "$me"
yourfilenames=`ls ./*.py`
for eachfile in $yourfilenames
do

  if [ "$eachfile" == "./run_experimental_namelist.py" ]; then
    echo "Skipping file: $eachfile"
    continue
  fi

  if [ "$eachfile" == "./run_stom_SOX.py" ]; then
    echo "Skipping file: $eachfile"
    continue
  fi

  if [ "$eachfile" != "./$me" ]; then
    echo "Running file: $eachfile"
    python $eachfile $overwrite

    # Check if the script ran successfully
    if [ $? -ne 0 ]; then

      # Remove the tmp directory if it exists
      if [ -d "tmp" ]; then
          rm -r tmp
      fi

      echo "Error running $eachfile"
      exit 1
    fi
  fi
done