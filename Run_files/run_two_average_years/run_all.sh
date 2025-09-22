#!/bin/bash

me="$(basename "$(test -L "$0" && readlink "$0" || echo "$0")")"
echo "$me"
yourfilenames=`ls ./*.py`
for eachfile in $yourfilenames
do
   if [ "$eachfile" != "./$me" ]; then
      echo "Running file: $eachfile"
      python $eachfile
   fi
done