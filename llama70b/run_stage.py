"""Run a stage's scripts in one process, so the 70B model is loaded once (common.load_model is memoised).

Usage (from the output directory, which holds capitals_full.csv, llama_config.json and every output):
    python /opt/job/run_stage.py stage1
    python /opt/job/run_stage.py script.py ROME_SOURCE=Japan:rome_late_edit.py ...

An argument "VAR=value,VAR2=value:script.py" runs script.py with those environment variables set.
Each script's output goes to <script>[_<tag>].log and to the console; log.txt records start, end and
status. A failing script is recorded and the next one still runs.
"""

import contextlib
import gc
import os
import runpy
import sys
import time
import traceback

from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STAGES = {
    # find the circuit (checkpoint 1 follows)
    "stage1": ["capitals_sanity_checks.py", "layer_finder.py", "clean_corrupted.py", "patch_top_neurons.py"],
    # output vs truth, layer knockouts, then the rank-one edits (Paris, then Tokyo on the same countries)
    "stage2": ["patch_combined_all.py", "truth_vs_output.py", "patch_early_late.py", "attention_knockout.py",
               "attention_knockout_layers.py",
               "rome_late_edit.py", "rome_full_strength.py", "rome_fewshot_truth.py",
               "ROME_SOURCE=Japan:rome_late_edit.py", "ROME_SOURCE=Japan:rome_fewshot_truth.py"],
}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def log(msg: str) -> None:
    line = f"=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg} ==="
    print(line, flush=True)
    with open("log.txt", "a") as f:
        f.write(line + "\n")


def run_one(arg: str) -> bool:
    env, script = {}, arg
    if ":" in arg:
        spec, script = arg.rsplit(":", 1)
        env = dict(kv.split("=", 1) for kv in spec.split(","))
    tag = "".join(f"_{v.lower()}" for v in env.values())
    name = f"{Path(script).stem}{tag}"
    old_env = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    log(f"start {name}")
    t0, ok = time.time(), True
    with open(f"{name}.log", "w") as f, contextlib.redirect_stdout(Tee(sys.__stdout__, f)), \
            contextlib.redirect_stderr(Tee(sys.__stderr__, f)):
        try:
            runpy.run_path(str(HERE / script), run_name="__main__")
        except SystemExit as e:
            ok = e.code in (None, 0)
        except BaseException:
            traceback.print_exc()
            ok = False
    for k, v in old_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    import common
    import torch as t
    if common._MODEL is not None:
        common._MODEL.reset_hooks()
        common._MODEL.zero_grad(set_to_none=True)
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()
    log(f"{name} {'ok' if ok else 'FAILED'} after {(time.time() - t0) / 60:.1f} min")
    return ok


if __name__ == "__main__":
    args = [a for x in sys.argv[1:] for a in STAGES.get(x, [x])]
    results = {a: run_one(a) for a in args}
    failed = [a for a, ok in results.items() if not ok]
    log(f"ALL DONE: {len(args) - len(failed)}/{len(args)} ok" + (f"; FAILED: {' '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)
