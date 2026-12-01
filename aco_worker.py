"""Worker function for running ONE population size's ACO-R hyperparameter
search (Table 7: population_size in {10, 20, 30}) inside its own separate
process, so all three population sizes can run concurrently instead of one
after another (see notebook section 12.2).

Must be a real, importable module - not code defined inside the notebook -
because concurrent.futures.ProcessPoolExecutor pickles a reference to the
target function ("aco_worker.run_aco_search") to send to each child process,
and it can't pickle something defined interactively in a notebook cell. Keep
this file in the same folder as the notebook, next to mlp_common.py.
"""
import pickle
import time
from pathlib import Path

from mlp_common import MLPACOProblem, seed_everything


def run_aco_search(pop_size, X_tr, y_tr, X_val, y_val, max_iters, archive_size,
                    seed, ckpt_dir, epochs=150, patience=15, min_epochs=40,
                    device_str='cpu', verbose=True):
    """Run ACO-R end-to-end for a single population size in this process.

    Pickles the result to ``<ckpt_dir>/aco_result_pop<pop_size>.pkl`` (same
    format/location the old sequential loop used) and returns that path as a
    plain string. The caller re-loads the pickle the same way it would load
    an already-cached checkpoint - one code path handles "freshly computed"
    and "loaded from disk" identically. (Returning the path instead of the
    result dict directly also keeps what crosses the process boundary small
    and free of any live CUDA state.)

    `device_str` (e.g. 'cuda:0', 'cuda:1', 'cpu') lets the caller spread the
    three parallel searches across multiple GPUs if more than one is
    available; with a single GPU, every worker shares 'cuda:0', which still
    typically gives a wall-clock speedup for models this small (a lot of the
    per-epoch time is Python/data-loader overhead that can overlap across
    processes, not raw GPU compute), but the benefit is hardware-dependent.
    """
    import torch  # imported inside the function (not at module top) so this
                   # process builds its own fresh CUDA context rather than
                   # inheriting one from wherever the module was first loaded
    from ikn_library import Task
    from ikn_library.algorithms import AntColonyOptimization

    ckpt_dir  = Path(ckpt_dir)
    ckpt_path = ckpt_dir / f'aco_result_pop{pop_size}.pkl'
    log_path  = ckpt_dir / f'progress_pop{pop_size}.log'

    def log(msg):
        # A worker process's stdout is usually NOT shown in the Jupyter
        # notebook's cell output (Jupyter only captures the kernel process's
        # own stdout), so progress is written to a small log file instead.
        # Tail it from a terminal, or from another notebook cell with
        # `print(Path(log_path).read_text())`, to watch progress live.
        line = f'{time.strftime("%H:%M:%S")}  {msg}'
        if verbose:
            with open(log_path, 'a') as f:
                f.write(line + '\n')

    log(f'=== ACO | population_size={pop_size} | device={device_str} | START ===')
    seed_everything(seed)
    t0 = time.time()

    problem = MLPACOProblem(
        X_tr, y_tr, X_val, y_val,
        epochs=epochs, patience=patience, min_epochs=min_epochs, random_state=seed,
        population_size=pop_size, device=device_str,
        verbose=False,   # per-eval prints from the class itself would go nowhere
                          # useful here; log() below gives a per-run summary instead
    )
    task = Task(problem=problem, max_iters=max_iters)   # minimizes 1 - val_F1
    algo = AntColonyOptimization(population_size=pop_size, archive_size=archive_size, seed=seed)
    best_x, best_fitness_run = algo.run(task)
    iters, scores = task.convergence_data()

    result = {
        'best_x': best_x, 'fitness': best_fitness_run,
        'best_f1': problem.best_f1, 'best_val_loss': problem.best_val_loss,
        'best_epoch': problem.best_epoch,
        'hparams': problem.decode(best_x),
        'convergence': (iters, scores),
        'loss_history': problem.loss_history,
        'f1_history': problem.f1_history,
        'n_trained': problem.n_trained,
        'duration': time.time() - t0,
    }
    with open(ckpt_path, 'wb') as f:
        pickle.dump(result, f)

    log(f'=== ACO | population_size={pop_size} | DONE | best val_F1={problem.best_f1:.4f} '
        f'(fitness=1-F1={best_fitness_run:.4f}) | epoch={problem.best_epoch} | '
        f'duration={(time.time()-t0)/60:.1f} min ===')
    return str(ckpt_path)
