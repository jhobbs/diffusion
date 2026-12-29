#!/bin/bash
# stages.sh SMALL ALL WORKERS: the solver runs for a session, in the order that keeps the GPU busy: the sets to judge by, a SMALL training set
# (in small/, for trials), then ALL.  Run from the project folder.  Marks what is finished: small.ok, all.ok
export OMP_NUM_THREADS=1; P="${PY:-.venv/bin/python} -W ignore experiments/flow/data.py"; D=experiments/flow/data; mkdir -p small $D
for s in "val ${EACH:-200}" "seen ${EACH:-200}" "test ${EACH:-300}" "odd ${EACH:-200}"; do set -- "$1" "$2" "$3" $s; $P $4 $5 --workers $3 || exit 1; done
for s in val seen; do ln -sf $PWD/$D/$s.npy $PWD/$D/${s}_times.npy small/; done
$P train $1 --workers $3 --out small && touch small.ok || exit 1
$P train $2 --workers $3 && touch all.ok
