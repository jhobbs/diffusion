#!/bin/bash
# the solver runs, on all cores; marks each finished set
cd /home/ubuntu/diffusion; export OMP_NUM_THREADS=1; w=$(( $(nproc --all) - 3 ))
for s in "val 200" "seen 200" "test 300" "odd 200" "train ${1:-12000}"; do set -- $s
  .venv/bin/python -W ignore experiments/flow/data.py $1 $2 --workers $w && touch data_$1.ok || exit 1; done
