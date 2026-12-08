#!/bin/bash
# One GPU, one job at a time (concurrent jobs ran out of memory on 2026-12-05).
cd "$(dirname "$0")"
./run_nops_si.sh > results/nops/si.log 2>&1
./run_overcooked.sh > results/overcooked/run.log 2>&1
./run_overcooked_si.sh > results/overcooked/run_si.log 2>&1
./run_overcooked_move.sh > results/overcooked/run_move.log 2>&1
echo QUEUE DONE
