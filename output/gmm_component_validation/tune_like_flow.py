"""Select GMM sizes using the archived flow tuning folds and restart seeds."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from run import CAP, CUT, ROOT, STARTS, candidates, fit_fold

FLOW_FOLDS = (
    ROOT / "data/synthetic/nf_spline_experiments"
    / "four_emissions_p995_hmmlearn_m10_l2_b8-16_s2_i150_batch2048_float64_cpu8x1_v2"
    / "tuning/normal"
)
DESTINATION = Path(__file__).resolve().parent / "flow_matched_2_to_5"
COUNTS = (2, 3, 4, 5)

def main():
    """Fit each candidate and select the lowest mean validation NLL per setting."""
    tuning = json.loads((FLOW_FOLDS / "tuning_request.json").read_text())["tuning"]
    assert tuning["n_starts"] == STARTS and tuning["max_iter"] == CAP
    assert tuning["replicates"] == [0, 1, 2]
    tasks = [task for task in candidates() if task[3] in COUNTS]
    assert len(tasks) == 96
    seed_sets = []
    for regime, family, replicate, _, _ in tasks:
        fold = FLOW_FOLDS / f"tune_{regime}_{family}_0_{replicate}.json"
        saved = json.loads(fold.read_text())
        assert saved["prefix_length"] == CUT and saved["validation_length"] == 4000
        seeds = {row["start"]: row["seed"] for row in saved["attempts"]}
        seed_sets.append([seeds[i] for i in range(STARTS)])
    with ProcessPoolExecutor(max_workers=7) as pool:
        scores = pd.DataFrame(pool.map(fit_fold, tasks, seed_sets))
    scores["selected_seed"] = [
        seeds[start] for seeds, start in zip(seed_sets, scores["selected_start"])
    ]
    groups = scores.groupby(["regime", "family", "components"])
    assert len(groups) == 32 and groups["replicate"].nunique().eq(3).all()
    assert np.isfinite(scores["validation_nll"]).all()
    means = groups["validation_nll"].mean().unstack("components").loc[:, list(COUNTS)]
    means["selected_components"] = means.idxmin(axis=1)
    DESTINATION.mkdir(exist_ok=True)
    scores.sort_values(["regime", "family", "replicate", "components"]).to_csv(
        DESTINATION / "fold_scores.csv", index=False
    )
    means.to_csv(DESTINATION / "selected_components.csv")
    print(means.to_string())

if __name__ == "__main__":
    main()
