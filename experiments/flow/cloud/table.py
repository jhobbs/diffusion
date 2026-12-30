"""A table of trials from their logs: python experiments/flow/cloud/table.py RUNS_DIR [NAME ...]

For each run: its last check (VAL of the averaged weights, RAW of the weights as they were, the same error on runs it trained on), the lowest VAL,
the training loss, the gradient's size before clipping and the share of steps clipped over the last 200 steps and (in brackets) the first 200, and its seconds."""
import os
import re
import sys

folder, wanted = sys.argv[1], sys.argv[2:]
print(f"{'run':14s} {'VAL':>9s} {'RAW':>9s} {'TRAINED':>9s} {'best VAL':>9s} {'loss':>9s}  {'grad (first)':>19s} {'clipped (first)':>15s} {'s':>5s}  settings")
for name in wanted or sorted(os.listdir(folder)):
    path = os.path.join(folder, name, "log.txt")
    if not os.path.exists(path):
        continue
    last = open(path).read().split("--- ")[-1]
    checks = re.findall(r"VAL (\S+)  TRAINED ON (\S+)(?:  RAW (\S+))?", last)
    steps = re.findall(r"step\s+(\d+)\s+(\d+) s  loss (\S+)(?:  grad (\S+)  clipped (\S+))?", last)
    if not checks:
        print(f"{name:14s} no checks yet")
        continue
    steps = steps or [("", "", "nan", "", "")]
    val, trained, raw = checks[-1]
    lowest = min(float(c[0]) for c in checks)
    _, seconds, loss, grad, clipped = steps[-1]
    settings = re.sub(r"^\S+: \d+ weights, ", "", last.splitlines()[0]).replace("on cuda; ", "").replace("init None, ", "")
    print(f"{name:14s} {float(val):9.2e} {float(raw or 'nan'):9.2e} {float(trained):9.2e} {lowest:9.2e} {float(loss):9.2e}  {grad or '-':>8s} ({steps[0][3] or '-':>8s}) {clipped or '-':>5s} ({steps[0][4] or '-':>5s}) {seconds:>5s}  {settings}")
