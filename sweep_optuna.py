import subprocess, sys, json, pathlib, sys, re, time
import argparse
import subprocess
import sys
import json
import pathlib
import re
import time
import optuna

ROOT = pathlib.Path(__file__).parent
PY = sys.executable
MAIN = str(ROOT / 'main.py')

ACC_PATTERN = re.compile(r"test_acc\s*[=:]\s*([0-9]*\.?[0-9]+)")


def parse_acc(text):
    m = ACC_PATTERN.search(text)
    if m:
        try:
            return float(m.group(1))
        except:
            return None
    return None


def run_main_with_params(params):
    args = [PY, MAIN,
            '--dataset', params.get('dataset', 'dryad'),
            '--input_field', 'X',
            '--preprocess', params.get('preprocess', 'raw'),
            '--snr_split', params.get('snr_split', 'none'),
            '--model', params['model'],
            '--epochs', str(params.get('epochs', 10)),
            '--batch_size', str(params.get('batch_size', 2048)),
            '--lr', str(params['lr']),
            '--device', params.get('device', 'cuda')
           ]
    p = subprocess.run(args, text=True, capture_output=True)
    out = (p.stdout or '') + '\n' + (p.stderr or '')
    acc = parse_acc(out)
    return acc, p.returncode, out


def objective(trial: optuna.trial.Trial):
    model = trial.suggest_categorical('model', ['mlp', 'cnn_deep', 'resnet1d50'])
    lr = trial.suggest_categorical('lr', [1e-3, 5e-4, 1e-4])
    batch_size = trial.suggest_categorical('batch_size', [2048])
    epochs = trial.suggest_int('epochs', 5, 20)

    params = {
        'model': model,
        'lr': lr,
        'batch_size': batch_size,
        'epochs': epochs,
        'device': 'cuda'
    }

    acc, code, out = run_main_with_params(params)

    # write per-trial log
    trial_id = trial.number if hasattr(trial, 'number') else int(time.time())
    outdir = ROOT / 'outputs'
    outdir.mkdir(exist_ok=True)
    try:
        (outdir / f'optuna_trial_{trial_id}.txt').write_text(out, encoding='utf-8')
    except Exception:
        pass

    if code != 0 or acc is None:
        trial.set_user_attr('stdout', out)
        # prune this trial (treat as failed)
        raise optuna.TrialPruned()
    trial.set_user_attr('stdout', out)
    return acc


def make_report(study, outdir: pathlib.Path):
    outdir.mkdir(exist_ok=True)
    best = {'best_params': study.best_params, 'best_value': study.best_value}
    with open(outdir / 'optuna_best.json', 'w', encoding='utf-8') as f:
        json.dump(best, f, indent=2)

    # trials summary
    trials = []
    for t in study.trials:
        trials.append({
            'number': t.number,
            'state': str(t.state),
            'value': None if t.value is None else float(t.value),
            'params': t.params,
            'datetime_start': str(t.datetime_start),
            'duration': (t.duration.total_seconds() if t.duration else None)
        })
    with open(outdir / 'optuna_trials.json', 'w', encoding='utf-8') as f:
        json.dump(trials, f, indent=2, ensure_ascii=False)

    # human-readable markdown report
    lines = []
    lines.append('# Optuna Sweep Report')
    lines.append('')
    lines.append(f"Best value: {study.best_value}")
    lines.append('')
    lines.append('Best params:')
    lines.append('')
    lines.append('```json')
    lines.append(json.dumps(study.best_params, indent=2, ensure_ascii=False))
    lines.append('```')
    lines.append('')
    lines.append('Trials:')
    lines.append('')
    for tr in trials:
        lines.append(f"- #{tr['number']} state={tr['state']} value={tr['value']} params={tr['params']}")

    (outdir / 'optuna_report.md').write_text('\n'.join(lines), encoding='utf-8')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--trials', type=int, default=50)
    p.add_argument('--storage', type=str, default=str(ROOT / 'optuna.db'))
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    storage_url = f"sqlite:///{args.storage}"
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(), pruner=optuna.pruners.MedianPruner(), storage=storage_url, load_if_exists=True)
    study.optimize(objective, n_trials=args.trials)
    print('Best params:', study.best_params)
    print('Best value:', study.best_value)
    make_report(study, ROOT / 'outputs')
