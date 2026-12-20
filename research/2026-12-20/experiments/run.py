"""Reproduce a complete original catalogue after preparing and checking its data."""
import argparse
from pathlib import Path
import subprocess
import sys
import os

from experiments.metrics import metadata
from experiments.replay import THRESHOLDS
from experiments.replay_identity import signature,ensure
from experiments.screen import HEADS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("catalogue", choices=THRESHOLDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--chile-source", type=Path)
    p.add_argument("--stage", choices=("all","predict","score","sensitivity","diagnostics"),default="all")
    args = p.parse_args()
    cat = args.catalogue
    folder = Path(".cache")/cat
    metadata(folder,cat)
    env = {**os.environ,"TAILWORK_MAXLOGR":"3.0"}
    def run(name,*params):
        print("Running",name,"on",cat,flush=True)
        subprocess.run([sys.executable,"-m","experiments."+name,*map(str,params)],env=env,check=True)
    if args.stage in ("predict","all"):
        os.environ["TAILWORK_MAXLOGR"] = env["TAILWORK_MAXLOGR"]
        key=signature(args.study,args.weights,folder,cat,HEADS,args.device,args.batch,"posteriors")
        ensure(folder/"identity_origin",key,[folder/(h+"_identity.npy") for h in HEADS])
        todo = [h for h in HEADS if not (folder/(h+"_identity.npy")).is_file()]
        if todo:
            run("replay",args.study,args.weights,folder,cat,"--heads",*todo,"--device",args.device,
                "--batch",args.batch)
        run("training_panel",args.study,args.weights,folder.parent,cat,"--device",args.device)
    if args.stage in ("score","all"):
        run("evaluate",args.study,cat)
        run("confirm",cat)
        run("guard_audit",cat)
        for method in ("sign_audit","anchor_audit","consensus"):
            run(method,cat)
    if args.stage in ("sensitivity","all"):
        run("prefix_check",args.study,args.weights,cat,"--device",args.device,"--batch",args.batch)
    if args.stage in ("diagnostics","all"):
        run("stress",cat,*(["--chile-source",args.chile_source] if cat=="chile" and args.chile_source else []))
        for method in ("stop_audit","active_audit","unseen_audit","frontier"):
            run(method,cat)


if __name__ == "__main__":
    main()
