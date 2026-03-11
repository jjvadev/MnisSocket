from typing import List, Tuple

import numpy as np


def stratified_sample(
    X: np.ndarray,
    Y: np.ndarray,
    n_samples: int,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrae exactamente n_samples del dataset (X, Y) respetando
    aproximadamente la proporcion de cada clase.

    X : (features, N)
    Y : (N,)
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(Y)
    total = Y.shape[0]

    selected = []
    for c in classes:
        idx_c = np.where(Y == c)[0]
        n_c = round(len(idx_c) / total * n_samples)
        n_c = min(n_c, len(idx_c))
        chosen = rng.choice(idx_c, size=n_c, replace=False)
        selected.append(chosen)

    idx_all = np.concatenate(selected) if selected else np.array([], dtype=np.int64)

    if len(idx_all) < n_samples:
        remaining = np.setdiff1d(np.arange(total), idx_all)
        extra = rng.choice(remaining, size=n_samples - len(idx_all), replace=False)
        idx_all = np.concatenate([idx_all, extra])
    elif len(idx_all) > n_samples:
        idx_all = rng.choice(idx_all, size=n_samples, replace=False)

    rng.shuffle(idx_all)
    return X[:, idx_all], Y[idx_all]


def stratified_split_workers(
    X: np.ndarray,
    Y: np.ndarray,
    n_workers: int,
    seed: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Divide (X, Y) en n_workers particiones balanceadas por clase.

    X : (features, N)
    Y : (N,)
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(Y)

    worker_indices = [[] for _ in range(n_workers)]

    for c in classes:
        idx_c = np.where(Y == c)[0]
        rng.shuffle(idx_c)

        for i, idx in enumerate(idx_c):
            worker_indices[i % n_workers].append(idx)

    batches = []
    for w in range(n_workers):
        w_idx = np.array(worker_indices[w], dtype=np.int64)
        rng.shuffle(w_idx)
        batches.append((X[:, w_idx], Y[w_idx]))

    return batches


def print_distribution(
    batches: List[Tuple[np.ndarray, np.ndarray]],
    label: str = "Workers",
) -> None:
    """
    Imprime la distribucion de clases de cada worker.
    """
    classes = list(range(10))
    print(f"\n  Distribucion de clases por worker [{label}]")
    print(f"  {'Worker':<8}", end="")
    for c in classes:
        print(f"  [{c}]", end="")
    print(f"  {'Total':>7}")
    print(f"  {'-' * 75}")

    for w, (_, Y_w) in enumerate(batches):
        print(f"  W{w:<7}", end="")
        for c in classes:
            print(f"  {np.sum(Y_w == c):>4}", end="")
        print(f"  {len(Y_w):>7}")
    print()