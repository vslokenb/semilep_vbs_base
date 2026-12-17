#!/usr/bin/env bash
# One line per cluster. Run each in its own tmux window: they are
# independent and meant to run at the same time.

# c01: 150 workers, predicted 5.03 h
./lpc/run_lpc.sh --executor dask --config config_validation_systematics.py --tag stitch2023_c01 --filter-years 2023_preBPix --filter-samples WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8,WtoLNu-2Jets_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8 --chunksize 15000 --scaleout 150 --cores-per-worker 1 --memory 6GB --queue workday --extra-options pipeline_2023preBPix/planner/plan_stitch/c01.yaml --process-separately --submit
