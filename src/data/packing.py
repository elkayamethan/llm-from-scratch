import numpy as np

from typing import Sequence


def fit_conversations(
    token_ids: np.ndarray,
    loss_mask: np.ndarray,
    *,
    row_length: int,
    end_id: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Cuts every conversation in 'token_ids' to fit in 'row_length' (including an extra closing end_id) while making sure it ends in a whole answer (contiguous block of Trues in 'loss_mask').
    Discards conversations which are impossible to cut down while keeping the invariant.
    Returns: (ndarray of the start of each kept conversation, ndarray of the length of each kept conversation, total number of truncated conversations, total number of dropped conversations).
    
    Note: A conversation cannot start with a 'supervised' token (True loss_mask).
    """

    if len(token_ids) != len(loss_mask):
        raise ValueError(f"token_ids and loss_mask must have the same length, received: {len(token_ids)} and {len(loss_mask)}")
    if row_length < 2:
        raise ValueError(f"row_length must be >= 2, received: {row_length}")
    last = int(token_ids[-1]) if len(token_ids) else None
    if last != end_id:
        raise ValueError(f"token_ids must end with end_id, received: last token={last}, end_id={end_id}")

    ends = np.flatnonzero(token_ids == end_id)
    starts = np.concatenate(([0], ends[:-1] + 1))
    supervised = loss_mask != 0
    supervised_starts = int(supervised[starts].sum())
    if supervised_starts:
        raise ValueError(f"the first token of every conversation must be unsupervised, received: {supervised_starts} supervised first tokens")

    answer_end = supervised[:-1] & ~supervised[1:]
    kept_starts: list[int] = []
    kept_lengths: list[int] = []
    truncated = dropped = 0
    for start, end in zip(starts.tolist(), ends.tolist()):
        prefix_lengths = np.flatnonzero(answer_end[start:end]) + 1
        fitting = prefix_lengths[prefix_lengths < row_length]
        if len(fitting) == 0:
            dropped += 1
            continue
        kept_starts.append(start)
        kept_lengths.append(int(fitting[-1]))
        truncated += len(fitting) < len(prefix_lengths)

    return np.array(kept_starts, dtype=np.int64), np.array(kept_lengths, dtype=np.int64), truncated, dropped


def pack_rows(lengths: Sequence[int], row_length: int) -> list[list[int]]:
    """
    Deterministically packs conversations of length 'lengths' into rows of length 'row_length' by best-fit decreasing.
    Returns: list (indexed by row) of conversation indices that were packed into that row.
    """
    
    bad = next((length for length in lengths if not 0 < length <= row_length), None)
    if bad is not None:
        raise ValueError(f"every length must be in [1, row_length], received: {bad}, row_length={row_length}")
    
    rows: list[list[int]] = []
    rows_by_room: list[list[int]] = [[] for _ in range(row_length + 1)]
    for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        fit = lengths[i]
        while fit <= row_length and not rows_by_room[fit]:
            fit += 1
        if fit > row_length:
            rows.append([])
            row, fit = len(rows) - 1, row_length
        else:
            row = rows_by_room[fit].pop()
        rows[row].append(i)
        rows_by_room[fit - lengths[i]].append(row)

    return rows
