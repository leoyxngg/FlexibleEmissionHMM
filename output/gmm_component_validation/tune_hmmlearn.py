"""Verify the component sweep using hmmlearn's GMMHMM estimator."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GMMHMM
from threadpoolctl import threadpool_limits

from flexible_emission_hmm import GaussianMixtureEmission
from run import CAP, CUT, STARTS, candidates
from tune_like_flow import COUNTS, FLOW_FOLDS

OUTPUT = Path(__file__).resolve().parent / "hmmlearn_2_to_5"
MIN_VARIANCE = 1e-6

class VarianceFlooredGMMHMM(GMMHMM):
    """Apply the benchmark variance floor after hmmlearn's native M-step."""

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        if not np.isfinite(self.covars_).all():
            raise FloatingPointError("Nonfinite covariance after native M-step")
        self.floor_hits += np.count_nonzero(self.covars_ < MIN_VARIANCE)
        np.maximum(self.covars_, MIN_VARIANCE, out=self.covars_)

def evaluate_fold(task):
    """Fit three native restarts and score the winning fit's validation suffix."""
    regime, family, replicate, count, path = task
    fold = FLOW_FOLDS / f"tune_{regime}_{family}_0_{replicate}.json"
    saved = json.loads(fold.read_text())
    assert saved["prefix_length"] == CUT and saved["validation_length"] == 4000
    seeds = {row["start"]: row["seed"] for row in saved["attempts"]}
    assert set(seeds) == set(range(STARTS))
    with np.load(path) as archive:
        sequence = archive["train__x"].reshape(-1, 1)
    assert len(sequence) == CUT + saved["validation_length"]
    train = sequence[:CUT]
    rows = []
    best_ll = -np.inf
    best_model = None
    with threadpool_limits(limits=1):
        for start in range(STARTS):
            seed = seeds[start]
            initial = GaussianMixtureEmission(3, count, MIN_VARIANCE, seed)
            initial.initialize(train)
            model = VarianceFlooredGMMHMM(
                n_components=3, n_mix=count, covariance_type="diag",
                n_iter=CAP, tol=CUT * 1e-6, random_state=seed,
                init_params="", implementation="log",
            )
            model.startprob_ = np.full(3, 1 / 3)
            model.transmat_ = np.full((3, 3), 1 / 3)
            model.means_ = initial.means.copy()
            model.weights_ = initial.mixture_weights.copy()
            model.covars_ = initial.covariances[..., 0].copy()
            model.floor_hits = 0
            ll = np.nan
            failure = ""
            try:
                model.fit(train)
                ll = model.score(train)
                if not np.isfinite(ll):
                    raise FloatingPointError("Nonfinite final training score")
            except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
                failure = str(error)
            rows.append(dict(
                regime=regime, family=family, replicate=replicate, components=count,
                start=start, seed=seed, training_ll=ll, updates=model.monitor_.iter,
                floor_hits=model.floor_hits, failure=failure,
            ))
            if not failure and ll > best_ll:
                best_ll, best_model = ll, model
        if best_model is None:
            return rows, dict(
                regime=regime, family=family, replicate=replicate, components=count,
                validation_nll=np.nan, failure="All three starts failed",
            )
        valid = [row for row in rows if not row["failure"]]
        winner = max(valid, key=lambda row: row["training_ll"])
        score = (best_ll - best_model.score(sequence)) / saved["validation_length"]
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite validation score for {task}")
        return rows, dict(**winner, validation_nll=score)

def main():
    """Save restart scores and select the lowest mean validation NLL per setting."""
    tasks = [task for task in candidates() if task[3] in COUNTS]
    assert len(tasks) == 96
    starts, folds = [], []
    with ProcessPoolExecutor(max_workers=7) as pool:
        futures = [pool.submit(evaluate_fold, task) for task in tasks]
        for future in as_completed(futures):
            attempts, result = future.result()
            starts.extend(attempts)
            folds.append(result)
            if len(folds) % 8 == 0:
                print(f"{len(folds)}/{len(tasks)} candidate-folds completed", flush=True)
    keys = ["regime", "family", "components", "replicate"]
    scores = pd.DataFrame(folds).set_index(keys).sort_index()
    assert scores.index.is_unique and len(starts) == 288
    groups = scores.groupby(keys[:3])["validation_nll"]
    assert len(groups) == 32 and groups.size().eq(3).all()
    complete_means = groups.mean().where(groups.count().eq(3))
    means = complete_means.unstack("components").loc[:, list(COUNTS)]
    means["selected_components"] = means.idxmin(axis=1)
    OUTPUT.mkdir(exist_ok=True)
    pd.DataFrame(starts).sort_values(keys + ["start"]).to_csv(
        OUTPUT / "restart_scores.csv", index=False
    )
    scores.to_csv(OUTPUT / "fold_scores.csv")
    means.to_csv(OUTPUT / "selected_components.csv")
    print(means.to_string())

if __name__ == "__main__":
    main()
