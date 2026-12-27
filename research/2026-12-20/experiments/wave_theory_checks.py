"""Reproduce the training-views tables using only synthetic observations."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import platform

import mpmath
import numpy as np
import scipy
from scipy.special import ndtri

from experiments import wave_theory as pop
from experiments import wave_theory_design as design
from experiments import wave_theory_extension as ext
from experiments import wave_theory_local as local
from experiments import wave_theory_sim as sim

DOCUMENTS = {
    "wave-theory-plan.md": "1da9b9c0be1ff963dccf986bab30f6d7a02fbf499d4a049679a88e4d0b330888",
    "wave-theory-extension.md": "9db24d47c9169a43cd3d8602e377669c37068f7bd95ad784823138b970cfef60",
    "wave-theory-local-checks.md": "3c8db1fad756a705c61107815f32ecd6533340b8c4451436ac439ce3a5138bfc"
}
DEST = Path("results/wave")


def check_plans():
    for name, expected in DOCUMENTS.items():
        if sha256((Path("docs") / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected synthetic specification in {name}")


def frontier_rows():
    support = [(m, sim.PV, .05) for m in (.08, .2, .3, .35, .5, .85, 1.5, 2.25)]
    support += [(sim.MU, .01, .02), (sim.MU, .001, .05), (sim.MU, .05, .05)]
    for config in support:
        case = [pop.frontier(*config, mixed=m) for m in (False, True)]
        statuses = tuple(item["decision"] for item in case)
        stage = {("impossible", "impossible"): "insufficient",
                 ("feasible", "impossible"): "sign_required",
                 ("feasible", "feasible"): "sign_free"}
        if statuses == ("impossible", "feasible"):
            raise ArithmeticError("A common solution must work for a known sign")
        for item in case:
            yield dict(**item, regime=stage.get(statuses, "undecided"))


def information_rows(name, law):
    for n in (1, 2, 4, 8, 16):
        for balanced in (False, True):
            positives = n//2 if balanced else n
            d = np.where(np.arange(n) < positives, 1, -1)
            value = law.weight(n, positives)
            direct = float(np.sum(d*np.linalg.solve(law.covariance(d), d)))
            if abs(value-direct) > 1.e-11:
                raise ArithmeticError("Covariance solve mismatch")
            count = 16//n
            yield dict(law=name, views=n, layout="balanced" if balanced else "same",
                       events=count, event_information=value, direct=direct,
                       per_record=value/n, error_16_high_records=design.sign_error(
                           sim.MU, count*value),
                       single_event_error=design.sign_error(sim.MU, value),
                       floor_one_event=design.sign_error(sim.MU, 1./law.tau2),
                       events_for_95=int(np.ceil(ndtri(.95)**2/(sim.MU**2*value))))


def peer_rows():
    # Each tuple contains the focal noise and two peers after removal of the
    # common source effect. All atoms in a list have equal probability.
    distributions = {
        "iid": list(itertools.product([-1., 0., 1.], repeat=3)),
        "split_iid": [(0., a, b) for a, b in itertools.product([-1., 1.], repeat=2)],
        "degenerate": [(0., 0., 0.)], "opposing": [(0., -1., 1.)],
        "reversal": [(0., 0., 0.)]}
    for law, atoms in distributions.items():
        for bias in (-3., -2., -1., -.5, 0., .5, 1., 2., 3.):
            noise, v, w = np.array(atoms).T
            if law == "reversal":
                v = w = np.full_like(noise, 2.*bias)
            x = bias+noise
            low = np.maximum(np.minimum(v, w)-x, 0.)
            up = np.maximum(x-np.maximum(v, w), 0.)
            np.testing.assert_array_equal(low-up, np.median([x, v, w], axis=0)-x)
            np.testing.assert_array_equal(low+up, (abs(x-v)+abs(x-w)-abs(v-w))/2.)
            signed = np.mean(low-up)
            yield dict(law=law, bias=bias, low=np.mean(low), up=np.mean(up),
                       signed=signed, adjusted=bias+4.*signed/3.,
                       mean_peer=np.mean((v+w)/2.-x))


def tables():
    primary = list(frontier_rows())
    known, mixed = [row for row in primary if (row["mu"], row["p"], row["goal"])
                    == (sim.MU, sim.PV, .05)]
    if known["regime"] != "sign_required":
        raise ArithmeticError("Focal law no longer has distinct sign requirements")
    z = known["witness_z"]
    yield "frontier", primary
    yield "test", sim.single_view(z, mixed["witness_z"])
    yield "information", [row for name, law in design.LAWS.items()
                          for row in information_rows(name, law)]
    yield "allocation", [dict(law=name, **design.allocation(law, strength, sim.PV, n))
                         for name, law in design.LAWS.items() for strength in (sim.MU, 1.5)
                         for n in (2, 4, 6, 8, 32, 128, 512, 2048)]
    yield "correspondence", [row for name, law in design.LAWS.items()
                             for balanced in (True, False)
                             for row in sim.correspondence(name, law, balanced, z)]
    yield "peers", list(peer_rows())

    additional = {k: v for k, v in design.LAWS.items() if k != "equal"}
    yield "affinity", [row for name, law in additional.items()
                       for row in ext.deficit_rows(name, law)]
    yield "gate", [row for name, law in additional.items() for row in ext.gate_rows(name, law)]
    yield "bounded", [dict(law=name, **ext.bounded_optimum(law, 1.))
                      for name, law in additional.items()]
    yield "local", local.local_rows()
    yield "cap", list(local.cap_rows())
    yield "kl", [local.kl_check()]


def encode(rows):
    content = io.StringIO()
    writer = csv.DictWriter(content, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if not all(isinstance(v, str) or np.isfinite(v) for v in row.values()):
            raise ArithmeticError("Nonfinite synthetic output")
        writer.writerow(row)
    return content.getvalue().encode()


def run(dest, verify):
    check_plans()
    manifest = dict(plans=DOCUMENTS, numpy=np.__version__, scipy=scipy.__version__,
                    python=platform.python_version(), mpmath=mpmath.__version__, seed=sim.SEED,
                    trials_per_layout=sim.N_GROUP, trials_per_class=sim.N_TEST, tables={})
    files = {}
    for name, rows in tables():
        filename = f"theory_{name}.csv"
        files[filename] = data = encode(rows)
        manifest["tables"][filename] = dict(rows=len(rows), sha256=sha256(data).hexdigest())
        print(filename, len(rows), flush=True)
    files["theory_manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True)+"\n").encode()
    if not verify:
        dest.mkdir(parents=True, exist_ok=True)
    for file, contents in files.items():
        path = dest / file
        if verify or path.exists():
            if path.read_bytes() != contents:
                raise ValueError(f"Different output in {path}. Rebuild in a fresh directory.")
        else:
            with path.open("xb") as f:
                f.write(contents)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEST)
    cli.add_argument("--verify", action="store_true", help="Require byte-identical existing results")
    args = cli.parse_args()
    run(args.out, args.verify)
