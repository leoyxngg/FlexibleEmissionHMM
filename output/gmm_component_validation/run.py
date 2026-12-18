"""Compare GMM component counts on chronological synthetic validation folds."""

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from hmmlearn import _hmmc

from flexible_emission_hmm import (
    BaumWelchTrainer,
    ExactInference,
    GaussianMixtureEmission,
    HMM,
    InferenceResult,
)

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
DATA = ROOT / "cluster_runs/hmm_100x100/data"
STARTS = 3
CAP = 300
CUT = 16_000

class CompiledInference(ExactInference):
    """Compute Baum-Welch statistics with hmmlearn's compiled scaled recursions."""

    def infer(self, states, log_emissions):
        """Return sequence likelihood, posteriors, and transition counts."""
        offsets = log_emissions.max(axis=1)
        emissions = np.exp(log_emissions - offsets[:, None])
        args = (states.start, states.transitions, emissions)
        likelihood, forward, scaling = _hmmc.forward_scaling(*args)
        backward = _hmmc.backward_scaling(*args, scaling)
        weights = forward * backward
        weights /= weights.sum(axis=1, keepdims=True)
        counts = _hmmc.compute_scaling_xi_sum(
            forward, states.transitions, backward, emissions
        )
        return InferenceResult(likelihood + offsets.sum(), weights, counts)

def candidates():
    """Yield paired folds for the first three development replicates."""
    for regime in ("mean", "volatility"):
        folder = DATA / regime
        for entry in json.loads((folder / "dataset_index.json").read_text()):
            rep = entry["replicate"]
            if rep in (0, 1, 2):
                for count in range(1, 6):
                    yield regime, entry["family"], rep, count, folder / entry["file"]

def fit_fold(task, seeds=None):
    """Select a start by training likelihood and score its validation suffix."""
    regime, family, rep, count, path = task
    with np.load(path) as archive:
        x = archive["train__x"].reshape(-1, 1)
    assert len(x) == 20_000
    scores = []
    best_model = None
    best_ll = -np.inf
    for start in range(STARTS):
        if seeds is None:
            payload = json.dumps([42, "tuning", regime, family, rep, start]).encode()
            seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
        else:
            seed = seeds[start]
        model = HMM(
            GaussianMixtureEmission(3, count, min_variance=1e-6, random_state=seed),
            inference=CompiledInference(),
            trainer=BaumWelchTrainer(max_iter=CAP, tol=CUT * 1e-6),
        ).fit(x[:CUT])
        ll = model.history[-1]
        assert np.isfinite(ll)
        scores.append(ll)
        if ll > best_ll:
            best_model, best_ll = model, ll
    states = best_model.states
    log_emissions = best_model.log_emissions(x)
    prefix_ll, _ = _hmmc.forward_log(states.start, states.transitions, log_emissions[:CUT])
    full_ll, _ = _hmmc.forward_log(states.start, states.transitions, log_emissions)
    assert np.isclose(prefix_ll, best_ll, rtol=1e-9)
    score = (prefix_ll - full_ll) / (len(x) - CUT)
    assert np.isfinite(score)
    return dict(
        regime=regime, family=family, replicate=rep, components=count,
        selected_start=int(np.argmax(scores)), training_ll=best_ll,
        validation_nll=score, updates=best_model.trainer.n_iter,
        converged=best_model.trainer.converged,
    )

def main():
    """Write per-fold validation results as workers complete the sweep."""
    from concurrent.futures import as_completed

    with ProcessPoolExecutor(max_workers=7) as pool:
        tasks = [pool.submit(fit_fold, task) for task in candidates()]
        with (OUTPUT / "fold_scores.csv").open("w", newline="") as handle:
            writer = None
            for task in as_completed(tasks):
                row = task.result()
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()

if __name__ == "__main__":
    main()
