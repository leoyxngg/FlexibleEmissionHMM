"""Prepare, submit, or collect the tuned GMM-HMM benchmark on DataCluster."""

import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile
import time

import flow_cluster as common

ROOT = Path(__file__).resolve().parents[1]
RUN = Path('cluster_runs/hmmlearn_gmm_100x100')
TIMING_RUN = Path('cluster_runs/hmmlearn_gmm_timing_100x100')
PLAN = RUN / 'plan.json'
TUNING = Path('output/gmm_component_validation')
SELECTION = TUNING / 'hmmlearn_2_to_5/selected_components.csv'
ARCHIVE = Path('cluster_runs/hmm_100x100/plan.json')
THREADS = dict.fromkeys(('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'), '1')

def prepare(run=RUN):
    """Stage the archived datasets, verified counts, and worker code locally."""
    original = common.read_json(ROOT / ARCHIVE)
    with (ROOT / SELECTION).open() as handle:
        counts = {(r['regime'], r['family']): int(r['selected_components'])
                  for r in csv.DictReader(handle)}
    if len(counts) != 8 or original['n_starts'] != 100:
        raise ValueError('Unexpected selection or benchmark dimensions')
    groups = {}
    for group in original['groups']:
        if group['base'] == 'gmm':
            groups[group['slug']] = dict(
                group, n_mix=counts[group['regime'], group['family']],
                dataset_hash=original['source_hashes'][group['dataset']],
            )
            groups[group['slug']].pop('settings')
    for regime, family in counts:
        reps = {g['replicate'] for g in groups.values()
                if (g['regime'], g['family']) == (regime, family)}
        if reps != set(range(100)):
            raise ValueError('Incomplete replicate coverage')
    files = {Path(g['dataset']) for g in groups.values()}
    files.update(Path(p) for p in ('pyproject.toml', 'uv.lock', 'README.md',
                 'scripts/hmmlearn_gmm_benchmark.py', 'scripts/flow_cluster.py'))
    files.update(p.relative_to(ROOT) for p in (ROOT / 'src').rglob('*.py'))
    files.update(TUNING / f for f in ('tune_hmmlearn.py', 'tune_like_flow.py', 'run.py'))
    files.add(SELECTION)
    hashes = {str(p): common.digest(ROOT / p) for p in files}
    if any(hashes[g['dataset']] != g['dataset_hash'] for g in groups.values()):
        raise ValueError('An archived dataset has changed')
    plan = dict(groups=groups, n_starts=100, sources=original['sources'], hashes=hashes,
                source_plan=original['id'], estimator='hmmlearn 0.3.3 GMMHMM')
    if run == TIMING_RUN:
        previous = common.read_json(ROOT / PLAN)
        receipt = common.read_json(ROOT / RUN / 'submission.json')
        if receipt['plan_id'] != previous['id']:
            raise ValueError('Original submission and plan disagree')
        worker_script = 'scripts/hmmlearn_gmm_benchmark.py'
        expected = {**previous, 'hashes': {**previous['hashes'],
                    worker_script: hashes[worker_script]}}
        del expected['id']
        if plan != expected:
            raise ValueError('Training inputs differ from the original tuned run')
        plan['timing_replay_of'] = previous['id']
    plan['id'] = common.object_digest(plan)
    plan_path = run / 'plan.json'
    if (ROOT / run / 'submission.json').exists():
        if common.read_json(ROOT / plan_path)['id'] != plan['id']:
            raise ValueError('A different plan has already been submitted')
    common.write_json(ROOT / plan_path, plan)
    payload = ROOT / run / 'payload'
    for relative in [*files, plan_path]:
        target = payload / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and common.digest(target) == common.digest(ROOT / relative):
            continue
        shutil.copyfile(ROOT / relative, target)
    print(f'Staged {len(groups)} jobs, {len(groups) * 100} starts. No jobs submitted.')

def submit(plan, machines, run=RUN):
    """Submit the staged jobs and save the DataCluster batch receipt."""
    from utsc_cluster import Client, Env

    receipt = ROOT / run / 'submission.json'
    if receipt.exists():
        raise FileExistsError(receipt)
    payload = ROOT / run / 'payload'
    plan_path = run / 'plan.json'
    for name, digest in {**plan['hashes'], str(plan_path): common.digest(ROOT / plan_path)}.items():
        if common.digest(payload / name) != digest:
            raise ValueError(f'Staged file changed: {name}')
    params = [dict(slug=s, plan_id=plan['id']) for s in sorted(plan['groups'])]
    command = ['python', '-u', 'scripts/hmmlearn_gmm_benchmark.py', 'worker']
    name = 'tuned-hmmlearn-gmm-100x100'
    if run == TIMING_RUN:
        command.append('--timing')
        name += '-timing'
    batch = Client().map(
        payload, command, params=params, env=Env.python(), name=name,
        cpus=4, memory_gb=6, machines=machines, gpus=0, timeout='4h', vars=THREADS,
        respect_gitignore=False,
    )
    common.write_json(receipt, dict(batch_id=batch.id, plan_id=plan['id'], jobs=[
        dict(slug=p['slug'], results_dir=str(j.results_dir), job_id=j.id)
        for p, j in zip(params, batch.jobs, strict=True)
    ]))
    print(batch.id)

def fit_lane(group, starts, timed=False):
    """Fit assigned starts and keep their best finite training likelihood."""
    import numpy as np
    from threadpoolctl import threadpool_limits

    sys.path.insert(0, str(ROOT / TUNING))
    from tune_hmmlearn import MIN_VARIANCE, GaussianMixtureEmission, VarianceFlooredGMMHMM

    with np.load(ROOT / group['dataset']) as archive:
        x = archive['train__x'].reshape(-1, 1)
    if len(x) != group['n_train']:
        raise ValueError('Unexpected training length')
    best, rows = None, []
    with threadpool_limits(limits=1):
        for start in starts:
            parts = json.dumps([*group['seed_parts'], start]).encode()
            seed = int.from_bytes(hashlib.sha256(parts).digest()[:4], 'little')
            count = group['n_mix']
            if timed:
                began = time.perf_counter()
            initial = GaussianMixtureEmission(3, count, MIN_VARIANCE, seed)
            initial.initialize(x)
            model = VarianceFlooredGMMHMM(
                n_components=3, n_mix=count, covariance_type='diag', random_state=seed,
                n_iter=group['max_iter'], tol=group['tolerance'], init_params='',
                implementation='log',
            )
            model.startprob_ = np.full(3, 1 / 3)
            model.transmat_ = np.full((3, 3), 1 / 3)
            model.means_ = initial.means.copy()
            model.weights_ = initial.mixture_weights.copy()
            model.covars_ = initial.covariances[..., 0].copy()
            model.floor_hits = 0
            row = dict(start=start, seed=seed, train_ll=None, error=None)
            try:
                model.fit(x)
                ll = model.score(x)
                if not np.isfinite(ll):
                    raise FloatingPointError('Nonfinite final likelihood')
                row['train_ll'] = float(ll)
                if best is None or ll > best['train_ll']:
                    best = dict(start=start, train_ll=float(ll), parameters={
                        key: getattr(model, key).tolist() for key in
                        ('startprob_', 'transmat_', 'means_', 'covars_', 'weights_')
                    })
            except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
                row['error'] = str(error)
            row.update(iterations=model.monitor_.iter, floor_hits=int(model.floor_hits))
            if timed:
                row['fit_seconds'] = time.perf_counter() - began
            rows.append(row)
    return rows, best

def worker(plan):
    """Run the one hundred starts assigned to one DataCluster job."""
    params = json.loads(os.environ['UTSC_PARAMS'])
    group = plan['groups'][params['slug']]
    if params['plan_id'] != plan['id'] or common.digest(ROOT / group['dataset']) != group['dataset_hash']:
        raise ValueError('Assigned plan or dataset changed')
    with ProcessPoolExecutor(max_workers=4) as pool:
        timed = 'timing_replay_of' in plan
        futures = [pool.submit(fit_lane, group, range(i, 100, 4), timed)
                   for i in range(4)]
        lanes = [f.result() for f in futures]
    starts = sorted((row for rows, _ in lanes for row in rows), key=lambda r: r['start'])
    candidates = [best for _, best in lanes if best is not None]
    best = max(candidates, key=lambda r: (r['train_ll'], -r['start']), default=None)
    common.write_json(Path(os.environ['OUT_DIR']) / 'fits.json', dict(
        plan_id=plan['id'], slug=group['slug'], starts=starts, best=best,
    ))

def collect_timing(plan, directory):
    """Average cumulative fitting seconds over replicates for each setting."""
    receipt = common.read_json(directory / 'submission.json')
    groups = plan['groups']
    jobs = receipt['jobs']
    if (receipt['plan_id'] != plan['id'] or len(jobs) != len(groups)
            or {job['slug'] for job in jobs} != set(groups)):
        raise ValueError('Incomplete or mismatched submission receipt')

    totals = {}
    for job in jobs:
        slug = job['slug']
        group = groups[slug]
        saved = common.read_json(Path(job['results_dir']) / 'out' / 'fits.json')
        rows = saved['starts']
        if (saved['slug'] != slug or saved['plan_id'] != plan['id']
                or [row['start'] for row in rows] != list(range(plan['n_starts']))):
            raise ValueError(f'Incomplete or mismatched initialization records: {slug}')
        for row in rows:
            seconds = row['fit_seconds']
            if (not math.isfinite(seconds) or seconds <= 0
                    or row['seed'] != common.start_seed(group, row['start'])):
                raise ValueError(f'Invalid timing or seed: {slug}, start {row["start"]}')
        key = (group['regime'], group['family'], group['n_mix'])
        totals.setdefault(key, {})[group['replicate']] = math.fsum(
            row['fit_seconds'] for row in rows
        )
    if len(totals) != 8 or any(set(r) != set(range(100)) for r in totals.values()):
        raise ValueError('Timing summary requires 100 replicates for all eight settings')
    target = directory / 'timing_summary.csv'
    with tempfile.NamedTemporaryFile(mode='w', newline='', dir=directory,
                                     delete=False) as handle:
        writer = csv.writer(handle)
        writer.writerow(['regime', 'family', 'n_mix', 'replicates',
                         'starts_per_replicate', 'mean_total_fit_seconds'])
        for key, reps in sorted(totals.items()):
            writer.writerow([*key, len(reps), plan['n_starts'],
                             math.fsum(reps.values()) / len(reps)])
    Path(handle.name).replace(target)
    print(target)

def main():
    """Dispatch local preparation, explicit submission, training, or collection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'submit', 'worker', 'collect'])
    parser.add_argument('--machines', type=int, default=220)
    parser.add_argument('--timing', action='store_true',
                        help='Use the separate per-initialization timing replay')
    args = parser.parse_args()
    run = TIMING_RUN if args.timing else RUN
    if args.action == 'prepare':
        prepare(run)
        return
    plan = common.read_json(ROOT / run / 'plan.json')
    if common.object_digest({k: v for k, v in plan.items() if k != 'id'}) != plan['id']:
        raise ValueError('Plan fingerprint mismatch')
    if args.action == 'submit':
        if args.machines < 1:
            parser.error('--machines must be positive')
        submit(plan, args.machines, run)
    elif args.action == 'worker':
        worker(plan)
    elif args.timing:
        collect_timing(plan, ROOT / run)
    else:
        from evaluate_hmmlearn_gmm import collect
        collect(plan, ROOT / RUN)

if __name__ == '__main__':
    main()
