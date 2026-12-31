#!/bin/bash
# the optimiser session's GPU work, from the project folder: as soon as the sets to judge by exist, L-BFGS polishes the trained network
# (old/all_w64.pt) on examples from the 200 `seen` runs, which it was trained on; then the trials of list3 once the small training set is there
for i in $(seq 600); do [ -e small/val_times.npy ] && break; sleep 2; done
mkdir -p heart; D=$PWD/experiments/flow/data
for s in val seen; do ln -sf $D/$s.npy $D/${s}_times.npy heart/; done; ln -sf $D/seen.npy heart/train.npy; ln -sf $D/seen_times.npy heart/train_times.npy
${PY:-.venv/bin/python} -W ignore experiments/flow/polish.py old/all_w64.pt polish --data_dir heart ${POLISH:-} > polish.out 2>&1; echo "polish exit $?" >> trials.log
bash experiments/flow/cloud/after.sh small.ok experiments/flow/cloud/study/list3
