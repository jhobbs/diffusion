#!/bin/bash
# the first stage's GPU work, from the project folder: the speed test and learning 16 runs by heart as soon as there is data, then the trials of list1
for i in $(seq 600); do [ -e tiny.ok ] && break; sleep 2; done
${PY:-.venv/bin/python} -W ignore experiments/flow/cloud/bench.py ${DEVICE:-cuda} > bench.out 2>&1
bash experiments/flow/cloud/after.sh tiny.ok experiments/flow/cloud/study/list0
bash experiments/flow/cloud/after.sh small.ok experiments/flow/cloud/study/list1
