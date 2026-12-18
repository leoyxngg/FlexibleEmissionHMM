"""Evaluate the native GHMM fits with the paper's synthetic benchmark metrics."""

from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import flow_cluster as common
import hmm_cluster
from hmmlearn_ghmm_model import restore
from repair_hmm_density import mixture_recovery

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=8)
def reference_kl(source, family):
    """Integrate KL against the moment-matched Gaussian once per generating family."""
    means, variances = source.true_moments()
    metrics, kl = mixture_recovery(
        source, family, np.ones((3, 1)), means[:, None], variances[:, None]
    )
    return np.array(kl), metrics["kl_quad_error_max"]


def gaussian_recovery(source, family, means, variances):
    """Compute true-to-fitted KL using the Gaussian cross-entropy identity."""
    true_means, true_vars = source.true_moments()
    baseline, error = reference_kl(source, family)
    # E_p[log Normal(x)] depends only on the first two moments of p.
    ratio = true_vars / variances
    kl = baseline + 0.5 * (
        ratio - 1 - np.log(ratio) + (true_means - means) ** 2 / variances
    )
    metrics = {
        "emission_kl": kl.mean(),
        "kl_quad_error_max": error,
        "mean_rmse": np.sqrt(np.mean((true_means - means) ** 2)),
        "variance_rmse": np.sqrt(np.mean((true_vars - variances) ** 2)),
        "moment_quad_error_max": 0.0,
    }
    return metrics, kl


def tail_counts(source, frame, predicted, variances, trans):
    """Count correct labels, aligned assignments, and width ranks within each band."""
    truth = frame.state.to_numpy(dtype=int)
    m, v = source.true_moments()
    distance = np.abs(frame.x.to_numpy() - m[truth]) / np.sqrt(v[truth])
    order = np.argsort(variances)
    ranks = np.argsort(order)
    rows = []
    for band, mask in (
        ("all", np.ones(len(truth), dtype=bool)),
        ("central", distance <= 1),
        ("intermediate", (distance > 1) & (distance <= 3)),
        ("extreme", distance > 3),
    ):
        counts = np.bincount(3 * truth[mask] + predicted[mask], minlength=9).reshape(
            3, 3
        )
        for i, j in np.ndindex(3, 3):
            rows.append(
                {
                    "band": band,
                    "true_state": i,
                    "predicted_state": j,
                    "width_rank": ranks[j],
                    "count": counts[i, j],
                }
            )
    return rows, {
        "least_persistent": trans.diagonal().min(),
        "broadest_state_persistence": trans[order[-1], order[-1]],
    }


def evaluate(group, source, experiment, records, protocol, destination):
    """Evaluate a winner selected exclusively by final training likelihood."""
    schedule = group["seeds"][protocol]
    attempts = [records[s] for s in schedule]
    valid = [i for i, r in enumerate(attempts) if r["error"] is None]
    selected = max(valid, key=lambda i: (attempts[i]["train_ll"], -i))
    best = attempts[selected]
    model = restore(best["parameters"])
    data = source.data(group["replicate"], group["family"])
    train = data["train"]
    x = train[["x"]].to_numpy()
    if len(x) != group["n_train"] or not np.isclose(
        model.score(x), best["train_ll"], rtol=1e-9, atol=1e-8
    ):
        raise ValueError(f"Winner replay mismatch: {group['slug']}")
    alignment = experiment.StateAlignment(3).fit(model.predict(x), train.state)
    order = np.argsort(alignment.mapping)
    means, variances = model.means_[order, 0], model._covars_[order, 0]
    trans = alignment.align_transitions(model.transmat_)
    recovery, kl = gaussian_recovery(source, group["family"], means, variances)
    identity = {
        "protocol": protocol,
        "regime": group["regime"],
        "family": group["family"],
        "replicate": group["replicate"],
        "model": "Gaussian HMM",
        "n_train": len(x),
    }
    total = sum(r["fit_seconds"] for r in attempts)
    fit = {
        "selected_start": selected,
        "train_ll": best["train_ll"],
        "train_nll": -best["train_ll"] / len(x),
        "iterations": best["iterations"],
        "converged": best["converged"],
        "fit_seconds": best["fit_seconds"],
        "total_fit_seconds": total,
        "mean_seconds_per_start": total / len(schedule),
        "failed_starts": len(schedule) - len(valid),
    }
    variants = source.variants(
        train, data["test"], group["replicate"], group["family"], len(x)
    )
    tables = {key: [] for key in ("results", "per_state", "confusion", "tail_counts")}
    directory = destination / protocol / group["slug"]
    directory.mkdir(parents=True, exist_ok=True)
    for condition, frame in variants.items():
        metrics, states, matrix, path, probabilities = experiment.evaluate(
            model, frame, source.transitions, alignment.mapping
        )
        if condition == "clean" and group["family"] == "Student-t":
            bands, persistence = tail_counts(source, frame, path, variances, trans)
            tables["tail_counts"].extend({**identity, **row} for row in bands)
            metrics.update(persistence)
        tables["results"].append(
            {**identity, "condition": condition, **fit, **metrics, **recovery}
        )
        for state in states:
            tables["per_state"].append(
                {
                    **identity,
                    "condition": condition,
                    **state,
                    "emission_kl": kl[state["state"]],
                }
            )
        for i, j in np.ndindex(matrix.shape):
            tables["confusion"].append(
                {
                    **identity,
                    "condition": condition,
                    "true_state": i,
                    "predicted_state": j,
                    "count": matrix[i, j],
                }
            )
        np.savez_compressed(
            directory / f"gaussian_{condition}.npz",
            predicted=path,
            probabilities=probabilities,
        )
    params = dict(
        **identity,
        **fit,
        mapping_learned_to_true=alignment.mapping.tolist(),
        aligned_transitions=trans.tolist(),
        means=means.tolist(),
        variances=variances.tolist(),
        aligned_initial_probs=model.startprob_[order].tolist(),
    )
    common.write_json(
        directory / "winner.json", {**params, "parameters": best["parameters"]}
    )
    tables["parameters"] = [params]
    tables["attempts"] = [
        {
            **identity,
            **{k: v for k, v in row.items() if k not in ("parameters", "history")},
            "start": i,
            "selected": i == selected,
        }
        for i, row in enumerate(attempts)
    ]
    return tables


def collect(plan, directory):
    """Validate complete coverage and publish separate summaries for both protocols."""
    receipt = common.read_json(directory / "submission.json")
    jobs = receipt["jobs"]
    groups = plan["groups"]
    if (
        receipt["plan_id"] != plan["id"]
        or len(jobs) != len(groups)
        or {j["slug"] for j in jobs} != set(groups)
    ):
        raise ValueError("Submission receipt does not cover the plan")
    files = {j["slug"]: Path(j["results_dir"]) / "out/fits.json" for j in jobs}
    missing = sum(not path.is_file() for path in files.values())
    if missing:
        raise FileNotFoundError(f"Awaiting downloaded fits from {missing} jobs")
    for name, digest in plan["evaluation_hashes"].items():
        if common.digest(ROOT / name) != digest:
            raise ValueError(f"Evaluation source changed: {name}")
    runtime = hmm_cluster.runtime(ROOT)
    sources = runtime.load_sources(ROOT, plan["sources"])
    output = directory / "comparison"
    tables = {}
    with threadpool_limits(limits=1):
        for slug, path in files.items():
            group = groups[slug]
            if (
                common.digest(ROOT / group["dataset"])
                != plan["hashes"][group["dataset"]]
            ):
                raise ValueError(f"Evaluation data changed: {slug}")
            saved = common.read_json(path)
            rows = saved["starts"]
            records = {r["seed"]: r for r in rows}
            expected = set(chain.from_iterable(group["seeds"].values()))
            if (
                saved["plan_id"] != plan["id"]
                or saved["slug"] != slug
                or set(records) != expected
                or len(rows) != len(expected)
                or any(
                    not np.isfinite(r["fit_seconds"]) or r["fit_seconds"] <= 0
                    for r in rows
                )
            ):
                raise ValueError(f"Invalid returned starts for {slug}")
            for protocol in group["seeds"]:
                evaluated = evaluate(
                    group,
                    sources[group["regime"]],
                    runtime.experiment,
                    records,
                    protocol,
                    output,
                )
                for key, values in evaluated.items():
                    tables.setdefault(key, []).extend(values)
    frames = {key: pd.DataFrame(values) for key, values in tables.items()}
    results = frames["results"]
    by = ["protocol", "regime", "family", "condition"]
    if results.duplicated(by + ["replicate"]).any():
        raise ValueError("Duplicate result rows")
    grouped = results.groupby(by)
    sizes = grouped.size()
    for name, n in (("main", 100), ("appendix_10", 10)):
        if len(sizes.loc[name]) != 32 or not sizes.loc[name].eq(n).all():
            raise ValueError(f"Incomplete evaluation for {name}")
    metrics = results.select_dtypes(include="number").columns.difference(
        ["replicate", "n_train", "selected_start"]
    )
    frames["summary"] = grouped[metrics].mean().assign(replicates=sizes).reset_index()
    tail = frames["tail_counts"]
    band = tail.assign(
        correct=tail["count"].where(tail.true_state == tail.predicted_state, 0),
        broad=tail["count"].where(tail.width_rank == 2, 0),
    )
    pooled = band.groupby(["protocol", "regime", "band"])[
        ["count", "correct", "broad"]
    ].sum()
    frames["tail_summary"] = pooled.assign(
        accuracy=pooled.correct / pooled["count"],
        broadest_fraction=pooled.broad / pooled["count"],
    ).reset_index()
    for name, frame in frames.items():
        temp = output / f".{name}.csv.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(output / f"{name}.csv")
    print(output / "summary.csv")
