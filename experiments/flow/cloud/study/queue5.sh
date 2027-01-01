#!/bin/bash
# the long SOAP run's GPU work, from the project folder: three short trials (list5) while the 24,000 runs are built, then the long run
# from scratch on all of them, then its scores on the validation runs.  HOURS: the long run's length; LONG: further options for it
bash experiments/flow/cloud/after.sh small.ok experiments/flow/cloud/study/list5 40
for i in $(seq 1800); do [ -e all.ok ] && break; sleep 2; done
[ -e all.ok ] || { echo "the runs never came" >> trials.log; exit 1; }
${PY:-.venv/bin/python} -W ignore experiments/flow/train.py soap_w64 --hours ${HOURS:-1.0} --optimiser soap --lr 3e-3 ${LONG:-} > long.out 2>&1; echo "long exit $?" >> trials.log
cp experiments/flow/cloud/score_trials.py .; ${PY:-.venv/bin/python} -W ignore score_trials.py experiments/flow/runs/soap_w64/best.pt > scores.out 2>&1
