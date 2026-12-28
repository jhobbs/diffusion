import sys; sys.path.insert(0,"experiments")
from flow import data,score
from flow.model import FlowJump
f,t=data.load("val")
for n in sys.argv[1:]:
    op=FlowJump.load(f"experiments/flow/runs/{n}/best.pt","cuda"); a,b=score.score(op,f,t),score.semigroup(op,f,t); print("==",n); score.show(a,b); print({k:(round(v,5) if not isinstance(v,bool) else v) for k,v in score.verdict(a,b).items()},flush=True)
