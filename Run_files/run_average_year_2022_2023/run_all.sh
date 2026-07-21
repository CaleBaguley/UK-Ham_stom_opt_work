#!/bin/bash

me="$(basename "$(test -L "$0" && readlink "$0" || echo "$0")")"
echo "$me"
yourfilenames=`ls ./*.py`
for eachfile in $yourfilenames
do
  #if [ "$eachfile" == "./run_experimental_namelist.sh" ]; then
  #  echo "Skipping file: $eachfile"
  #  continue
  #fi

  #if [ "$eachfile" == "./run_stom_SOX.sh" ]; then
  #  echo "Skipping file: $eachfile"
  #  continue
  #fi

  if [ "$eachfile" != "./$me" ]; then
    echo "Running file: $eachfile"
    python $eachfile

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