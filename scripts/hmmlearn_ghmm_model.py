"""Fit and restore the univariate Gaussian HMM for the synthetic benchmark."""

import time
from types import SimpleNamespace

import numpy as np
from hmmlearn.base import ConvergenceMonitor
from hmmlearn.hmm import GaussianHMM
from threadpoolctl import threadpool_limits

from flexible_emission_hmm import GaussianEmission


class AbsoluteGainMonitor(ConvergenceMonitor):
    """Use the benchmark's absolute sequence log-likelihood tolerance."""

    @property
    def converged(self):
        """Check the absolute change between two successive likelihoods."""
        return self.iter >= self.n_iter or (
            len(self.history) >= 2
            and abs(self.history[-1] - self.history[-2]) <= self.tol
        )


class BenchmarkGaussianHMM(GaussianHMM):
    """Apply the benchmark's stopping and variance rules to hmmlearn EM."""

    def _do_estep(self, x, lengths):
        stats, likelihood = super()._do_estep(x, lengths)
        if not np.isfinite(likelihood):
            raise FloatingPointError("Nonfinite training log-likelihood")
        # hmmlearn checks convergence after the next M-step. Stop at the
        # parameters whose likelihood already satisfied the original rule.
        history = self.monitor_.history
        self.at_tolerance = bool(history and abs(likelihood - history[-1]) <= self.tol)
        return stats, likelihood

    def _do_mstep(self, stats):
        if self.at_tolerance:
            return
        unsupported = stats["post"] <= np.finfo(float).eps
        old_means = self.means_[unsupported].copy()
        old_vars = self._covars_[unsupported].copy()
        empty_rows = stats["trans"].sum(axis=1) == 0
        old_transitions = self.transmat_[empty_rows].copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            super()._do_mstep(stats)
        self.means_[unsupported] = old_means
        self._covars_[unsupported] = old_vars
        self.transmat_[empty_rows] = old_transitions
        if not np.isfinite(self._covars_).all():
            raise FloatingPointError("Nonfinite fitted variance")
        np.maximum(self._covars_, self.min_covar, out=self._covars_)

    @property
    def states(self):
        """Expose the chain to the existing synthetic evaluator."""
        return SimpleNamespace(start=self.startprob_, transitions=self.transmat_)

    def posterior(self, x):
        """Return the sequence likelihood and smoothed state probabilities."""
        likelihood, probabilities = self.score_samples(x)
        return SimpleNamespace(
            log_likelihood=likelihood, responsibilities=probabilities
        )


def fit_lane(group, seeds, root):
    """Fit independent starts and record elapsed time and each finite checkpoint."""
    with np.load(root / group["dataset"]) as archive:
        x = archive["train__x"].reshape(-1, 1)
    if len(x) != group["n_train"]:
        raise ValueError("Unexpected training sequence length")
    rows = []
    floor = group["settings"]["min_variance"]
    with threadpool_limits(limits=1):
        for seed in seeds:
            began = time.perf_counter()
            model = BenchmarkGaussianHMM(
                n_components=3,
                covariance_type="diag",
                covars_prior=0.0,
                min_covar=floor,
                random_state=seed,
                init_params="",
                tol=group["tolerance"],
                n_iter=group["max_iter"],
                implementation="log",
            )
            model.monitor_ = AbsoluteGainMonitor(model.tol, model.n_iter, False)
            row = {"seed": seed, "error": None}
            try:
                initial = GaussianEmission(3, min_variance=floor, random_state=seed)
                initial.initialize(x)
                model.startprob_ = np.full(3, 1 / 3)
                model.transmat_ = np.full((3, 3), 1 / 3)
                model.means_ = initial.means
                model.covars_ = initial.covariances[:, :, 0]
                model.fit(x)
                final = float(model.score(x))
                if not np.isfinite(final):
                    raise FloatingPointError("Nonfinite final training log-likelihood")
                history = list(model.monitor_.history)
                if not model.at_tolerance:
                    history.append(final)
                gain = history[-1] - history[-2]
                row.update(
                    train_ll=final,
                    iterations=len(history) - 1,
                    history=history,
                    converged=abs(gain) <= model.tol,
                    likelihood_decreases=int(np.sum(np.diff(history) < -1e-6)),
                    final_gain_per_observation=gain / len(x),
                    parameters={
                        "startprob_": model.startprob_.tolist(),
                        "transmat_": model.transmat_.tolist(),
                        "means_": model.means_.tolist(),
                        "covars_": model._covars_.tolist(),
                    },
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                row["error"] = str(error)
            row["fit_seconds"] = time.perf_counter() - began
            rows.append(row)
    return rows


def restore(parameters):
    """Restore the selected native model for prediction and evaluation."""
    model = BenchmarkGaussianHMM(n_components=3, covariance_type="diag", init_params="")
    for key, values in parameters.items():
        setattr(model, key, np.asarray(values))
    model.n_features = 1
    return model
