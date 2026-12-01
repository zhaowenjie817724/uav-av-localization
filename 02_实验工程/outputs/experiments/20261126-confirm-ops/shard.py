"""Run one piece of a frozen server.py stage so that independent pieces can run side by side.
Every call goes through the frozen server.py functions; only the scheduling differs.
  render <i> <k>            evaluation recordings i, i+k, ... (k=1 is the full frozen pass, which re-verifies every hash)
  infer <stage> <family> <seed>
  yolox <stage> | recheck | benchmark | export"""
import os, sys
HERE = "/workspace/starss23-confirm/outputs/experiments/20261126-confirm"
os.chdir(HERE); sys.path.insert(0, HERE)
import frozen, server
mode, args = sys.argv[1], sys.argv[2:]
frozen.verify_freeze()
cfg = server.config("/workspace/starss23-confirm/server-config.json")
server.WORK.mkdir(exist_ok=True); server.assert_no_eval_labels(cfg); server.bootstrap(cfg)
if mode == "render":
    i, k = map(int, args)
    full = server.media_records
    server.media_records = lambda stage: dict(list(full(stage).items())[i::k])
    server.render(cfg, "eval")
elif mode == "infer":
    stage, family, seed = args[0], args[1], int(args[2])
    assert seed in frozen.SEEDS
    frozen.SEEDS = (seed,)
    server.infer(cfg, stage, (family,))
elif mode == "yolox":
    server.yolox(cfg, args[0])
else:
    {"recheck": server.recheck, "benchmark": server.benchmark, "export": server.export}[mode](cfg)
print("finished", mode, *args, flush=True)
