#!/bin/bash

run_experimental="experimental=False"
run_impairment="impairment=False"

# Handle input commands
if [[ $# -gt 0 ]]; then
  # loop through all arguments
  for arg in "$@"; do
    if [[ $arg == "experimental=True" ]]; then
      echo "Plotting experimental run data"
      run_experimental="experimental=True"
    elif [[ $arg == "experimental=False" ]]; then
      echo "Not plotting experimental run data"
      run_experimental="experimental=False"
    elif [[ $arg == "impairment=True" ]]; then
      echo "Plotting impairment run data"
      run_impairment="impairment=True"
    elif [[ $arg == "impairment=False" ]]; then
      echo "Not plotting impairment run data"
      run_impairment="impairment=False"
    else
      echo "Invalid argument passed to script: $arg"
      exit 1
    fi
  done
fi

echo ""
echo ""
echo "Running file: Anual_productivity.py"
python Anual_productivity.py $run_experimental $run_impairment

echo ""
echo ""
echo "Running file: Plot_time_series.py"
python Plot_timeseries.py $run_experimental $run_impairment

echo ""
echo ""
echo "Running file: Calc_deviation_from_observation.py"
python Calc_deviation_from_observation.py $run_experimental $run_impairment

echo ""
echo ""
echo "Running file: Plot_deviation_from_observation.py"
python Plot_deviation_from_observation.py $run_experimental $run_impairment
