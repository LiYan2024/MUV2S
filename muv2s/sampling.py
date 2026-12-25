"""Balanced, with-replacement sampling from the four-language training job."""

import math

import numpy as np

FOUR = ("es", "it", "pt", "fr")


def pools(labels, languages):
    groups = {lang: [] for lang in languages}
    if not groups or len(groups) != len(languages):
        raise ValueError("Specify distinct languages")
    for i, lang in enumerate(labels):
        if lang not in groups:
            raise ValueError(f"Unexpected training language: {lang}")
        groups[lang].append(i)
    if not all(groups.values()):
        raise ValueError("Empty language pool")
    return groups


def encoder_batches(labels, seed, epoch, batch_size=2, world=8, accumulate=4, languages=FOUR):
    """Yield unsharded monolingual microbatches. Shard by rank without shuffling again."""
    groups = pools(labels, languages)
    slots = world * accumulate
    if min(batch_size, world, accumulate) <= 0 or slots % len(groups):
        raise ValueError("Need a positive integer number of rank-batches per language")
    rng = np.random.RandomState(seed + epoch)
    updates = math.ceil(len(labels) / (slots * batch_size))
    for _ in range(updates):
        for _ in range(slots // len(groups)):
            for lang in rng.permutation(languages):
                yield rng.choice(groups[lang], batch_size, replace=True).tolist()


def decoder_batches(labels, steps, seed, rank, world, batch_size, languages=FOUR):
    """Pass seed + epoch as seed; all ranks must use the same order and seed."""
    groups = pools(labels, languages)
    total = world * batch_size
    if not 0 <= rank < world or batch_size <= 0 or steps < 0 or total % len(groups):
        raise ValueError("Invalid rank, steps or global batch for language balancing")
    rng = np.random.RandomState(seed)
    for _ in range(steps):
        batch = np.concatenate(
            [rng.choice(group, total // len(groups), replace=True) for group in groups.values()]
        )
        rng.shuffle(batch)
        yield batch[rank * batch_size : (rank + 1) * batch_size].tolist()
