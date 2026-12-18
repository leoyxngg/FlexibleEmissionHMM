"""Prepare, submit, and collect the matched synthetic hmmlearn GHMM experiment."""

import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import flow_cluster as common

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("cluster_runs/hmmlearn_ghmm_100x100")
ARCHIVE = Path("cluster_runs/hmm_100x100/plan.json")
SCRIPT = "scripts/hmmlearn_ghmm_benchmark.py"
THREADS = dict.fromkeys(
    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"), "1"
)


def prepare():
    """Stage the verified 0.995 datasets and both recorded seed schedules."""
    old = common.read_json(ROOT / ARCHIVE)
    if (old["persistence"], old["n_starts"], old["n_replicates"]) != (0.995, 100, 100):
        raise ValueError("Unexpected source benchmark")
    legacy = {}
    with (ROOT / common.SAVED_RUN / "attempts.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "Gaussian HMM" and int(row["n_train"]) == 20000:
                key = row["regime"], row["family"], int(row["replicate"])
                legacy.setdefault(key, {})[int(row["start"])] = int(row["seed"])
    groups = {}
    for group in old["groups"]:
        if group["base"] != "gaussian":
            continue
        seeds = {"main": [common.start_seed(group, i) for i in range(100)]}
        if group["replicate"] < 10:
            key = group["regime"], group["family"], group["replicate"]
            seeds["appendix_10"] = [legacy[key][i] for i in range(10)]
        groups[group["slug"]] = {**group, "seeds": seeds}
    if len(groups) != 800 or len(legacy) != 80:
        raise ValueError("Incomplete dataset coverage")
    files = {Path(g["dataset"]) for g in groups.values()}
    files.update(p.relative_to(ROOT) for p in (ROOT / "src").rglob("*.py"))
    files.update(
        map(
            Path,
            (
                SCRIPT,
                "scripts/hmmlearn_ghmm_model.py",
                "scripts/flow_cluster.py",
                "pyproject.toml",
                "README.md",
                "uv.lock",
            ),
        )
    )
    hashes = {str(p): common.digest(ROOT / p) for p in files}
    for g in groups.values():
        if hashes[g["dataset"]] != old["source_hashes"][g["dataset"]]:
            raise ValueError(f"Dataset changed: {g['slug']}")
    plan = {
        "groups": groups,
        "sources": old["sources"],
        "source_plan": old["id"],
        "hashes": hashes,
    }
    plan["evaluation_hashes"] = {
        name: digest
        for name, digest in old["source_hashes"].items()
        if Path(name).name in ("manifest.json", "dataset_index.json")
    }
    plan["id"] = common.object_digest(plan)
    directory = ROOT / RUN
    if (directory / "submission.json").exists() and common.read_json(
        directory / "plan.json"
    ) != plan:
        raise ValueError("A different plan was already submitted")
    common.write_json(directory / "plan.json", plan)
    for path in [*files, RUN / "plan.json"]:
        target = directory / "payload" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    count = sum(
        len(set(chain.from_iterable(g["seeds"].values()))) for g in groups.values()
    )
    print(f"Staged {len(groups)} jobs and {count:,} distinct fits.")


def submit(plan, machines):
    """Submit the staged worker with four CPUs per replicate."""
    from utsc_cluster import Client, Env

    receipt = ROOT / RUN / "submission.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    payload = ROOT / RUN / "payload"
    if common.read_json(payload / RUN / "plan.json") != plan:
        raise ValueError("Staged plan changed")
    for name, digest in plan["hashes"].items():
        if common.digest(payload / name) != digest:
            raise ValueError(f"Staged file changed: {name}")
    slugs = sorted(plan["groups"])
    batch = Client().map(
        payload,
        ["python", "-u", SCRIPT, "worker"],
        env=Env.python(),
        params=[{"slug": s, "plan_id": plan["id"]} for s in slugs],
        cpus=4,
        memory_gb=6,
        gpus=0,
        machines=machines,
        timeout="4h",
        vars=THREADS,
        name="hmmlearn-ghmm-100x100",
        respect_gitignore=False,
    )
    common.write_json(
        receipt,
        {
            "batch_id": batch.id,
            "plan_id": plan["id"],
            "jobs": [
                {"slug": s, "job_id": j.id, "results_dir": str(j.results_dir)}
                for s, j in zip(slugs, batch.jobs, strict=True)
            ],
        },
    )
    print(batch.id)


def worker(plan):
    """Fit all unique seeds assigned to one dataset and publish their checkpoints."""
    from hmmlearn_ghmm_model import fit_lane

    task = json.loads(os.environ["UTSC_PARAMS"])
    group = plan["groups"][task["slug"]]
    key = group["dataset"]
    if (
        task["plan_id"] != plan["id"]
        or common.digest(ROOT / key) != plan["hashes"][key]
    ):
        raise ValueError("Assignment or dataset mismatch")
    seeds = list(dict.fromkeys(chain.from_iterable(group["seeds"].values())))
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fit_lane, group, seeds[i::4], ROOT) for i in range(4)]
        rows = [r for f in futures for r in f.result()]
    valid = {r["seed"] for r in rows if r["error"] is None}
    if any(valid.isdisjoint(schedule) for schedule in group["seeds"].values()):
        raise RuntimeError("All starts failed for a required comparison")
    common.write_json(
        Path(os.environ["OUT_DIR"]) / "fits.json",
        {"plan_id": plan["id"], "slug": group["slug"], "starts": rows},
    )


def main():
    """Dispatch the requested benchmark action."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "submit", "worker", "collect"])
    parser.add_argument("--machines", type=int, default=220)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return
    plan = common.read_json(ROOT / RUN / "plan.json")
    if common.object_digest({k: v for k, v in plan.items() if k != "id"}) != plan["id"]:
        raise ValueError("Plan fingerprint mismatch")
    if args.action == "submit":
        submit(plan, args.machines)
    elif args.action == "worker":
        worker(plan)
    else:
        from evaluate_hmmlearn_ghmm import collect

        collect(plan, ROOT / RUN)


if __name__ == "__main__":
    main()
