"""Shared model / training / ACO-problem code for the ChEMBL360 anti-TB MLP
notebook.

This used to live directly inside notebook cells. It has been factored out
into its own importable module for one reason: running the population_size
= 10 / 20 / 30 ACO-R searches (Table 7) in parallel with
concurrent.futures.ProcessPoolExecutor requires the worker's target function
(see aco_worker.py) to be importable from a real module. A function or class
defined interactively inside a notebook cell cannot be pickled and sent to a
child process - only something with a proper "module.name" path can. Keep
this file in the same folder as the notebook.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from ikn_library.problems import Problem

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_everything(seed=42):
    """Seed Python, NumPy, and PyTorch (CPU & CUDA) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TorchMLP(nn.Module):
    """Feed-forward MLP for binary classification, runs on CUDA if available."""
    def __init__(self, input_dim, hidden_sizes, dropout=0.3):
        super().__init__()
        layers, in_dim = [], input_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_torch_mlp(X_tr, y_tr, hidden_sizes, lr=0.001,
                     epochs=100, batch_size=512, patience=10,
                     dropout=0.3, pos_weight_val=None,
                     min_epochs=30, device=None, verbose=False,
                     X_eval=None, y_eval=None, return_history=False,
                     use_scheduler=True, restore_best=True):
    """Train a TorchMLP.

    When X_eval/y_eval is given: early stopping and "best epoch" are both
    judged on EVAL loss (never train loss, which just keeps dropping and
    would defeat the point of holding out an eval set), and - matching the
    ikn-library docs' explicit warning to "never score the last epoch" -
    the returned model's weights are restored to the epoch with the lowest
    eval loss (like Keras `EarlyStopping(restore_best_weights=True)`), not
    whatever epoch training happened to stop at. `history['best_epoch']`
    records that epoch (1-indexed) for use as a frozen epoch budget later.
    With no X_eval, early stopping falls back to train-loss plateau.
    """
    if device is None:
        device = DEVICE

    y_arr = y_tr.values if hasattr(y_tr, 'values') else np.array(y_tr)

    if pos_weight_val is None:
        n_neg, n_pos = (y_arr == 0).sum(), (y_arr == 1).sum()
        pos_weight_val = n_neg / max(n_pos, 1)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)

    X_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_arr, dtype=torch.float32).to(device)

    loader  = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    model   = TorchMLP(X_tr.shape[1], hidden_sizes, dropout=dropout).to(device)
    opt     = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    sched   = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5,
                                                    patience=8, min_lr=1e-7) \
              if use_scheduler else None

    if X_eval is not None:
        y_eval_arr = y_eval.values if hasattr(y_eval, 'values') else np.array(y_eval)
        Xe_t = torch.tensor(X_eval, dtype=torch.float32).to(device)
        ye_t = torch.tensor(y_eval_arr, dtype=torch.float32).to(device)

    history = {'train_loss': [], 'train_acc': [], 'eval_loss': [], 'eval_acc': [],
               'best_epoch': None}
    monitor_loss, no_imp = float('inf'), 0
    best_eval_loss, best_epoch, best_state = float('inf'), None, None

    for ep in range(epochs):
        model.train()
        ep_loss, ep_correct, ep_n = 0.0, 0, 0
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            with torch.no_grad():
                pred = (torch.sigmoid(logits) >= 0.5).float()
                ep_correct += (pred == yb).sum().item()
                ep_n += yb.size(0)
        ep_loss /= len(loader)
        history['train_loss'].append(ep_loss)
        history['train_acc'].append(ep_correct / max(ep_n, 1))

        if X_eval is not None:
            model.eval()
            with torch.no_grad():
                logits_e = model(Xe_t)
                loss_e   = loss_fn(logits_e, ye_t).item()
                pred_e   = (torch.sigmoid(logits_e) >= 0.5).float()
                acc_e    = (pred_e == ye_t).float().mean().item()
            history['eval_loss'].append(loss_e)
            history['eval_acc'].append(acc_e)

            if sched is not None:
                sched.step(loss_e)

            # Best-epoch tracking + early stopping both judged on EVAL loss
            if loss_e < best_eval_loss - 1e-4:
                best_eval_loss, best_epoch, no_imp = loss_e, ep + 1, 0
                if restore_best:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= patience and ep + 1 >= min_epochs:
                    if verbose:
                        print(f'  Early stop at epoch {ep+1}/{epochs} (best eval epoch {best_epoch})')
                    break
        else:
            if sched is not None:
                sched.step(ep_loss)
            # No eval set: fall back to train-loss plateau (used e.g. inside
            # k-fold CV training, where the held-out fold must stay unseen)
            if ep_loss < monitor_loss - 1e-4:
                monitor_loss, no_imp = ep_loss, 0
            else:
                no_imp += 1
                if no_imp >= patience and ep + 1 >= min_epochs:
                    if verbose:
                        print(f'  Early stop at epoch {ep+1}/{epochs}')
                    break

    if X_eval is not None:
        history['best_epoch'] = best_epoch
        if restore_best and best_state is not None:
            model.load_state_dict(best_state)

    if return_history:
        return model, history
    return model


def predict_torch_mlp(model, X, device=None, batch_size=2048, threshold=0.5):
    """Predict binary labels (0/1) from a trained TorchMLP."""
    if device is None:
        device = DEVICE
    model.eval()
    X_t, preds = torch.tensor(X, dtype=torch.float32).to(device), []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            logits = model(X_t[i:i+batch_size])
            preds.append((torch.sigmoid(logits) >= threshold).cpu().numpy())
    return np.concatenate(preds).astype(int)


def predict_proba_torch_mlp(model, X, device=None, batch_size=2048):
    """Predict the positive-class probability (sigmoid output) from a
    trained TorchMLP - needed for threshold-free metrics like AUC-ROC,
    which predict_torch_mlp's binarized 0/1 output cannot provide."""
    if device is None:
        device = DEVICE
    model.eval()
    X_t, probs = torch.tensor(X, dtype=torch.float32).to(device), []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            logits = model(X_t[i:i+batch_size])
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


class MLPACOProblem(Problem):
    """MLP hyperparameter search space (Table 6) for ACO-R, following the
    ikn-library docs' MLP tuning recipe, with one deliberate deviation from
    the docs' generic default: the outer search objective here is F1
    (the metric this study reports), not validation loss.

    Search vector x (all in [0, 1], mapped by decode()):
      x[0]             -> number of layers   (1-3, categorical)
      x[1], x[2], x[3]  -> neurons per layer (64-384, independent per layer)
      x[4]             -> learning rate      (3e-5 - 5e-3, log-scale)
      x[5]             -> dropout rate       (0.15 - 0.4)
      x[6]             -> batch size         (32 - 64, integer)

    Fitness = 1 - val_F1 on a single held-out split (minimized <=> val_F1
    maximized). What is kept is the RECIPE (hyperparameters + the epoch at
    which val_loss bottomed out) - no model weights are saved here, matching
    the docs' "the weights that won are the weights that happened to suit
    this validation set" caution. Val loss is tracked purely as a diagnostic;
    it never affects fitness.

    `device` is an explicit constructor argument (rather than a bare global,
    as earlier notebook-only versions of this class used) specifically so a
    worker process running one population size on its own GPU (or on CPU)
    can pass its own device in - see aco_worker.py.
    """

    MAX_LAYERS = 3
    MIN_NEURON, MAX_NEURON = 64, 384   # widened from 256 - baseline already tests 64/128/256,
                                        # so capping ACO at the same ceiling leaves it no room
                                        # to find anything baseline hasn't already tried
    MIN_LR, MAX_LR = 3e-5, 5e-3        # floor lowered again from 1e-4 - every winning candidate
                                        # in the previous run landed right at the 1e-4 floor
                                        # (one exactly at it), a classic sign the true optimum
                                        # may lie further down; this checks whether that's a
                                        # real trend or a plateau
    MIN_DROPOUT, MAX_DROPOUT = 0.15, 0.4
    MIN_BATCH, MAX_BATCH = 32, 64

    def __init__(self, X_tr, y_tr, X_val, y_val,
                 epochs=150, patience=15, min_epochs=40, random_state=42,
                 population_size=None, verbose=True, device=None):
        super().__init__(dimension=self.MAX_LAYERS + 4, lower=0.0, upper=1.0)
        self.X_tr, self.y_tr   = X_tr, y_tr
        self.X_val, self.y_val = X_val, y_val
        self.epochs, self.patience, self.min_epochs = epochs, patience, min_epochs
        self.random_state    = random_state   # FIXED across every evaluation - see docs caveat #3
        self.population_size = population_size   # only used to label the printed iteration #
        self.verbose         = verbose
        self.device = torch.device(device) if isinstance(device, str) else (device or DEVICE)

        self.best_fitness = np.inf   # best (lowest) 1 - val_F1 found so far - the actual fitness
        self.best_f1       = None    # val F1 at that point (== 1 - best_fitness once found)
        self.best_val_loss = None    # val_loss at that point (diagnostic only)
        self.best_epoch    = None    # epoch val_loss bottomed out - the frozen epoch budget for refit
        self.best_hparams  = None
        self.n_trained = 0
        self._cache, self._cache_hit = {}, 0

        # per-evaluation history, used to print progress and plot loss alongside F1
        self.loss_history = []
        self.f1_history    = []

    def decode(self, x):
        n_layers = min(int(x[0] * self.MAX_LAYERS), self.MAX_LAYERS - 1) + 1
        span = self.MAX_NEURON - self.MIN_NEURON
        hidden_sizes = tuple(
            self.MIN_NEURON + min(int(x[i + 1] * (span + 1)), span)
            for i in range(n_layers)
        )
        log_lo, log_hi = np.log10(self.MIN_LR), np.log10(self.MAX_LR)
        lr = float(10 ** (log_lo + x[self.MAX_LAYERS + 1] * (log_hi - log_lo)))
        dropout = float(self.MIN_DROPOUT + x[self.MAX_LAYERS + 2] *
                        (self.MAX_DROPOUT - self.MIN_DROPOUT))
        b_span = self.MAX_BATCH - self.MIN_BATCH
        batch_size = self.MIN_BATCH + min(int(x[self.MAX_LAYERS + 3] * (b_span + 1)), b_span)
        return {
            'hidden_sizes': hidden_sizes,
            'learning_rate': lr,
            'dropout': dropout,
            'batch_size': int(batch_size),
        }

    def _cache_key(self, hp):
        return f"{hp['hidden_sizes']}_{round(hp['learning_rate'], 6)}_" \
               f"{round(hp['dropout'], 3)}_{hp['batch_size']}"

    def _evaluate(self, x):
        hp = self.decode(x)
        key = self._cache_key(hp)
        if key in self._cache:
            self._cache_hit += 1
            return self._cache[key]

        seed_everything(self.random_state)   # SAME seed every time - deterministic across candidates
        try:
            model, history = train_torch_mlp(
                self.X_tr, self.y_tr, hp['hidden_sizes'],
                lr=hp['learning_rate'], epochs=self.epochs,
                batch_size=hp['batch_size'], dropout=hp['dropout'],
                patience=self.patience, min_epochs=self.min_epochs,
                pos_weight_val=1.0, device=self.device, use_scheduler=True,
                X_eval=self.X_val, y_eval=self.y_val, return_history=True,
            )
            val_loss = float(min(history['eval_loss']))   # diagnostic only now
            epoch    = history['best_epoch']
            val_pred = predict_torch_mlp(model, self.X_val, device=self.device)
            val_f1   = f1_score(self.y_val, val_pred, zero_division=0)
        except Exception as e:
            print(f'  [WARN] Fitness evaluation error: {e}')
            val_loss, val_f1, epoch = float('inf'), 0.0, None   # failed run -> worst possible fitness

        fitness = 1.0 - val_f1   # the actual optimization objective (minimized)

        self.n_trained += 1
        self.loss_history.append(val_loss)
        self.f1_history.append(val_f1)

        is_new_best = fitness < self.best_fitness
        if is_new_best:
            self.best_fitness, self.best_hparams = fitness, hp
            self.best_f1, self.best_val_loss, self.best_epoch = val_f1, val_loss, epoch

        if self.verbose:
            iter_label = (f'iter {(self.n_trained - 1) // self.population_size + 1:>2}'
                          if self.population_size else f'eval {self.n_trained:>3}')
            tag = '  <-- new best (val_F1)' if is_new_best else ''
            print(f'    [{iter_label}] eval {self.n_trained:>4} | '
                  f'val_F1={val_f1:.4f} (fitness=1-F1={fitness:.4f}) | '
                  f'val_loss={val_loss:.4f}{tag}')

        self._cache[key] = fitness
        return fitness
