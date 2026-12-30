#!/bin/bash
# after.sh MARKER LIST [MINUTES, 30]: waits for the file MARKER, then runs the trials of LIST ("name args" lines) one after another.  From the project folder
for i in $(seq $(( ${3:-30} * 20 ))); do [ -e $1 ] && break; sleep 3; done
[ -e $1 ] || { echo "$1 never came"; exit 1; }
TRAIN=experiments/flow/train.py bash trials.sh < $2
