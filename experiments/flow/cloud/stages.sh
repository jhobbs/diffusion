#!/bin/bash
# stages.sh SMALL ALL WORKERS [WORKERS_FOR_ALL]: the solver runs for a session, in the order that keeps the GPU busy: the sets to judge by, a SMALL
# training set (in small/, for trials), then ALL (0: none).  Run from the project folder.  Marks what is finished: tiny.ok, small.ok, all.ok
# SETS="val:200 seen:200" chooses the sets to judge by; TINY=16 also makes that many training runs in tiny/, to see whether a network can learn them by heart
export OMP_NUM_THREADS=1; P="${PY:-.venv/bin/python} -W ignore experiments/flow/data.py"; D=experiments/flow/data; mkdir -p small tiny $D
for s in ${SETS:-val:200 seen:200 test:300 odd:200}; do $P ${s%:*} ${s#*:} --workers $3 || exit 1; done
for to in small tiny; do for s in val seen; do ln -sf $PWD/$D/$s.npy $PWD/$D/${s}_times.npy $to/; done; done
if [ -n "$TINY" ]; then $P train $TINY --workers $3 --out tiny && touch tiny.ok || exit 1; fi
$P train $1 --workers $3 --out small && touch small.ok || exit 1
[ "$2" -gt 0 ] && $P train $2 --workers ${4:-$3} && touch all.ok; true
