#!/usr/bin/env python3
"""Optuna search over finetune.py. Minimises best-epoch VALIDATION macro ST-RAE
(regression) or -macro MCC (classification). Test metrics are never read."""
import argparse, json, subprocess, sys
from pathlib import Path
import optuna

p = argparse.ArgumentParser()
p.add_argument('--study', required=True)
p.add_argument('--task', default='regression')
p.add_argument('--space', choices=['base', 'reg', 'warmup'], default='base')
p.add_argument('--trials', type=int, default=5, help='number of trials for THIS worker')
p.add_argument('--epochs', type=int, default=8)
p.add_argument('--worker', type=int, default=0, help='worker id; sets the sampler seed')
args = p.parse_args()

root = Path('runs/optuna') / args.study
root.mkdir(parents=True, exist_ok=True)
key = 'macro_ST-RAE' if args.task == 'regression' else 'macro_MCC'
sign = 1 if args.task == 'regression' else -1


def make_storage(path):
    """File-based journal: safe for several workers on a shared file system."""
    try:
        from optuna.storages.journal import JournalFileBackend      # Optuna >= 4
        backend = JournalFileBackend(path)
    except ImportError:
        from optuna.storages import JournalFileStorage              # Optuna 3.x
        backend = JournalFileStorage(path)
    return optuna.storages.JournalStorage(backend)


def objective(trial):
    params = {
        'model.encoder_lr': trial.suggest_float('encoder_lr', 1e-6, 1e-4, log=True),
        'model.readout_lr': trial.suggest_float('readout_lr', 1e-4, 3e-3, log=True),
        'train.batch_size': trial.suggest_categorical('batch_size', [8, 16, 32]),
    }
    if args.space == 'reg':
        params['train.weight_decay'] = trial.suggest_float('weight_decay', 1e-6, 1e-1, log=True)
        params['train.l2sp'] = trial.suggest_float('l2sp', 1e-4, 10.0, log=True)
    if args.space == 'warmup':
        params['model.warmup_epochs'] = trial.suggest_int('warmup_epochs', 0, 6)
    run_dir = root / f'trial_{trial.number:03d}'
    cmd = [sys.executable, 'finetune.py', f'task={args.task}', f'train.epochs={args.epochs}',
           'eval_test=false', f'hydra.run.dir={run_dir}'] + [f'{k}={v}' for k, v in params.items()]
    subprocess.run(cmd, check=True)
    val = json.loads((run_dir / 'validation_metrics.json').read_text())
    (run_dir / 'best.pt').unlink(missing_ok=True)   # keep home quota small
    return sign * val[key]


study = optuna.create_study(
    study_name=args.study, direction='minimize',
    storage=make_storage(str(root / 'journal.log')), load_if_exists=True,
    sampler=optuna.samplers.TPESampler(seed=args.worker, constant_liar=True))
study.optimize(objective, n_trials=args.trials, catch=(subprocess.CalledProcessError,))

done = [t for t in study.trials if t.value is not None]
print(f'Completed trials so far: {len(done)}')
if done:
    print('Best value:', sign * study.best_value)
    print('Best params:', study.best_params)
    (root / 'best.json').write_text(json.dumps(
        {'value': sign * study.best_value, 'params': study.best_params}, indent=2))