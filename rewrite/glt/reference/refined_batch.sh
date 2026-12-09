#!/bin/bash
# Usage on the GPU instance: /root/search/refined_batch.sh BATCH_FILE
# Each line of the batch file is "TASK NAME arguments"; runs /root/TASK/run_variant.sh NAME arguments, three at a time.
xargs -P 3 -L 1 bash -c 'task=$0; /root/$task/run_variant.sh "$@"' < "$1"
touch "$1.done"
