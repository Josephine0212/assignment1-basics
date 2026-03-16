from __future__ import annotations

import numpy as np
import torch


def get_batch(dataset: np.ndarray, batch_size: int, context_length: int, device: str):
    assert dataset.ndim == 1, "dataset must be a 1D numpy array"

    max_start = len(dataset) - context_length
    assert max_start > 0, "dataset is too short for the requested context_length"

    # 合法起点范围: [0, len(dataset) - context_length - 1]
    starts = np.random.randint(0, max_start, size=batch_size)

    x_list = []
    y_list = []
    for s in starts:
        x_list.append(dataset[s : s + context_length])
        y_list.append(dataset[s + 1 : s + context_length + 1])

    x = torch.tensor(np.stack(x_list), dtype=torch.long, device=device)
    y = torch.tensor(np.stack(y_list), dtype=torch.long, device=device)
    return x, y