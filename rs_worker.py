"""Random-search / TPE (Optuna) workers, same search space / fitness / training
protocol as the ACO-R search (notebook section 12.6). Importable module so it
can run inside ProcessPoolExecutor workers.

Fitness = validation F1 read from the best-epoch (restored) weights, one fixed
training seed for every candidate, early stopping 150 / 15 / 40, and the SAME
use_scheduler=True as MLPACOProblem._evaluate. All search-space bounds are read
from MLPACOProblem itself, so Random Search / TPE can never drift away from the
ACO-R space (v2: the first version used lr floor 1e-4 and no scheduler).
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


def _decode(n_layers, neurons, lr, dropout, batch):
    return {
        'hidden_sizes': tuple(int(n) for n in list(neurons)[:int(n_layers)]),
        'learning_rate': float(lr),
        'dropout': float(dropout),
        'batch_size': int(batch),
    }


def _evaluate(hp, X_tr, y_tr, X_val, y_val, train_seed, epochs, patience,
              min_epochs, device):
    from mlp_common import train_torch_mlp, predict_torch_mlp, seed_everything
    seed_everything(train_seed)
    model, hist = train_torch_mlp(
        X_tr, y_tr, hp['hidden_sizes'], lr=hp['learning_rate'], epochs=epochs,
        batch_size=hp['batch_size'], dropout=hp['dropout'], patience=patience,
        min_epochs=min_epochs, pos_weight_val=1.0, device=device,
        use_scheduler=True, X_eval=X_val, y_eval=y_val, return_history=True,
    )
    pred = predict_torch_mlp(model, X_val, device=device)
    f1 = float(f1_score(y_val, pred, zero_division=0))
    best_epoch = hist.get('best_epoch') or len(hist['train_loss'])
    return f1, float(min(hist['eval_loss'])), int(best_epoch)


def run_search(method, run, n_evals, X_tr, y_tr, X_val, y_val, ckpt_dir,
               base_seed=42, train_seed=42, epochs=150, patience=15,
               min_epochs=40, device_str='cuda:0'):
    """method: 'random' | 'tpe'. `run` indexes an independent run (sampler seed
    = base_seed + 100*run). Returns the checkpoint path."""
    import torch
    device = torch.device(device_str)
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True)
    log = open(ckpt_dir / f'progress_{method}_run{run}.log', 'w')
    hist = []

    def record(hp, f1, val_loss, best_epoch):
        hist.append({'hp': hp, 'f1': f1, 'val_loss': val_loss,
                     'best_epoch': best_epoch})
        best = max(h['f1'] for h in hist)
        log.write(f'eval {len(hist)}/{n_evals} f1={f1:.4f} best={best:.4f}\n')
        log.flush()
        return f1

    def evaluate(hp):
        return _evaluate(hp, X_tr, y_tr, X_val, y_val, train_seed, epochs,
                         patience, min_epochs, device)

    seed = base_seed + 100 * run
    from mlp_common import MLPACOProblem as P
    if method == 'random':
        rng = np.random.default_rng(seed)
        lo, hi = np.log10(P.MIN_LR), np.log10(P.MAX_LR)
        for _ in range(n_evals):
            hp = _decode(rng.integers(1, P.MAX_LAYERS + 1),
                         rng.integers(P.MIN_NEURON, P.MAX_NEURON + 1, size=P.MAX_LAYERS),
                         10 ** rng.uniform(lo, hi),
                         rng.uniform(P.MIN_DROPOUT, P.MAX_DROPOUT),
                         rng.integers(P.MIN_BATCH, P.MAX_BATCH + 1))
            record(hp, *evaluate(hp))
    elif method == 'tpe':
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            nl = trial.suggest_int('n_layers', 1, P.MAX_LAYERS)
            neurons = [trial.suggest_int(f'n{i}', P.MIN_NEURON, P.MAX_NEURON) for i in range(nl)]
            hp = _decode(nl, neurons,
                         trial.suggest_float('lr', P.MIN_LR, P.MAX_LR, log=True),
                         trial.suggest_float('dropout', P.MIN_DROPOUT, P.MAX_DROPOUT),
                         trial.suggest_int('batch', P.MIN_BATCH, P.MAX_BATCH))
            return record(hp, *evaluate(hp))

        study = optuna.create_study(
            direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_evals)
    else:
        raise ValueError(method)
    log.close()

    best = max(hist, key=lambda h: h['f1'])
    result = {
        'method': method, 'run': run, 'n_evals': len(hist),
        'best_f1': best['f1'], 'fitness': 1 - best['f1'],
        'best_epoch': best['best_epoch'], 'best_val_loss': best['val_loss'],
        'hparams': best['hp'],
        'f1_history': [h['f1'] for h in hist],
        'loss_history': [h['val_loss'] for h in hist],
    }
    path = ckpt_dir / f'{method}_run{run}.pkl'
    with open(path, 'wb') as f:
        pickle.dump(result, f)
    return str(path)
