"""Evaluate native GMM-HMM checkpoints using the original benchmark metrics."""

from pathlib import Path
from types import SimpleNamespace

from hmmlearn.hmm import GMMHMM
import numpy as np
import pandas as pd

import flow_cluster as common
import hmm_cluster
from repair_hmm_density import mixture_recovery

ROOT = Path(__file__).resolve().parents[1]

class NativeEvaluationModel(GMMHMM):
    """Expose a fitted native model through the benchmark evaluation interface."""

    @property
    def states(self):
        """Expose the native initial and transition probabilities."""
        return SimpleNamespace(start=self.startprob_, transitions=self.transmat_)

    def posterior(self, x):
        """Return the native likelihood and smoothed state probabilities."""
        ll, probabilities = self.score_samples(x)
        return SimpleNamespace(log_likelihood=ll, responsibilities=probabilities)

def evaluate(group, best, source, experiment):
    """Align on training labels and score the winner on all archived test conditions."""
    data = source.data(group['replicate'], group['family'])
    train = data['train'].iloc[:group['n_train']]
    x = train[['x']].to_numpy()
    model = NativeEvaluationModel(n_components=3, n_mix=group['n_mix'])
    for key in ('startprob_', 'transmat_', 'weights_', 'means_', 'covars_'):
        setattr(model, key, np.array(best['parameters'][key]))
    if not np.isclose(model.score(x), best['train_ll'], rtol=1e-9):
        raise ValueError('Restored model did not reproduce the training likelihood')
    mapping = experiment.StateAlignment(3).fit(model.predict(x), train.state).mapping
    order = np.argsort(mapping)
    recovery, kl = mixture_recovery(
        source, group['family'], model.weights_[order], model.means_[order, :, 0],
        model.covars_[order, :, 0],
    )
    variants = source.variants(train, data['test'], group['replicate'],
                               group['family'], len(train))
    rows, states, confusion = [], [], []
    for condition, frame in variants.items():
        metrics, per_state, matrix, _, _ = experiment.evaluate(
            model, frame, source.transitions, mapping,
        )
        rows.append(dict(condition=condition, **metrics, **recovery))
        for state in per_state:
            states.append(dict(condition=condition, **state, emission_kl=kl[state['state']]))
        for i, j in np.ndindex(matrix.shape):
            confusion.append(dict(condition=condition, true_state=i,
                                  predicted_state=j, count=int(matrix[i, j])))
    return dict(results=rows, per_state=states, confusion=confusion)

def collect(plan, directory):
    """Validate all returned fits and publish replicate-level and mean metrics."""
    receipt = common.read_json(directory / 'submission.json')
    groups = plan['groups']
    jobs = receipt['jobs']
    if (receipt['plan_id'] != plan['id'] or len(jobs) != len(groups)
            or {j['slug'] for j in jobs} != set(groups)):
        raise ValueError('Receipt does not cover the plan')
    fit_files = {j['slug']: Path(j['results_dir']) / 'out' / 'fits.json' for j in jobs}
    missing = [path for path in fit_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} of {len(jobs)} jobs await collection')
    runtime = hmm_cluster.runtime(ROOT)
    sources = runtime.load_sources(ROOT, plan['sources'])
    tables = {key: [] for key in ('results', 'per_state', 'confusion', 'attempts')}
    for job in jobs:
        slug = job['slug']
        group = groups[slug]
        saved = common.read_json(fit_files[slug])
        attempts, best = saved['starts'], saved['best']
        if (saved['slug'] != slug or saved['plan_id'] != plan['id']
                or [a['start'] for a in attempts] != list(range(plan['n_starts']))):
            raise ValueError(f'Invalid job coverage for {slug}')
        for a in attempts:
            seed = runtime.experiment.initialization_seed(group['seed_parts'], a['start'])
            if a['seed'] != seed:
                raise ValueError(f'Incorrect seed in {slug}')
        valid = [r for r in attempts if r['error'] is None and np.isfinite(r['train_ll'])]
        if not valid:
            raise ValueError(f'No finite fit for {slug}')
        winner = max(valid, key=lambda r: (r['train_ll'], -r['start']))
        if (best['start'], best['train_ll']) != (winner['start'], winner['train_ll']):
            raise ValueError(f'Incorrect winner for {slug}')
        cache = directory / 'evaluation' / f'{slug}.json'
        fit_hash = common.object_digest(saved)
        if cache.exists() and common.read_json(cache)['fit_hash'] == fit_hash:
            metrics = common.read_json(cache)['metrics']
        else:
            metrics = evaluate(group, best, sources[group['regime']], runtime.experiment)
            common.write_json(cache, dict(fit_hash=fit_hash,
                              metrics=runtime.experiment.reference.json_safe(metrics)))
        identity = {k: group[k] for k in ('regime', 'family', 'replicate', 'n_mix', 'n_train')}
        identity.update(model='GMM HMM', selected_start=winner['start'])
        for key, rows in {**metrics, 'attempts': attempts}.items():
            tables[key].extend({**identity, **r} for r in rows)
    result = pd.DataFrame(tables['results'])
    by = ['regime', 'family', 'n_mix', 'condition']
    if result.duplicated(by + ['replicate']).any() or len(result) != 3200:
        raise ValueError('Incomplete test-condition coverage')
    grouped = result.groupby(by)
    if not grouped.size().eq(100).all():
        raise ValueError('Incomplete replicate coverage for summary')
    metrics = result.select_dtypes('number').columns.difference(
        ['replicate', 'selected_start', 'n_mix', 'n_train']
    )
    output = directory / 'comparison'
    output.mkdir(exist_ok=True)
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(output / f'{key}.csv', index=False)
    means = grouped[metrics].mean()
    means.insert(0, 'replicates', grouped.size())
    means.to_csv(output / 'summary.csv')
