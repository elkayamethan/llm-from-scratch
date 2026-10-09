import math

import numpy as np
import pytest

from data.packing import fit_conversations, pack_rows

END = 9


def _stream(*masks: str) -> tuple[np.ndarray, np.ndarray]:
    """Conversations written as loss masks, one '0' or '1' per token: every token is 1, and each conversation is closed by END at mask 0"""
    tokens = [t for m in masks for t in [1] * len(m) + [END]]
    mask = [int(c) for m in masks for c in m + "0"]
    return np.array(tokens), np.array(mask, dtype=np.uint8)


def test_fit_keeps_each_conversation_up_to_its_last_supervised_span() -> None:
    tokens, mask = _stream("0110", "00111000", "0011", "000")
    starts, lengths, truncated, dropped = fit_conversations(tokens, mask, row_length=100, end_id=END)
    assert starts.tolist() == [0, 5, 14] and lengths.tolist() == [3, 5, 4]
    assert truncated == 0 and dropped == 1


@pytest.mark.parametrize("row_length, length, truncated", [(10, 8, 0), (9, 8, 0), (8, 3, 1), (4, 3, 1)])
def test_fit_cuts_after_the_last_supervised_span_that_fits(row_length: int, length: int, truncated: int) -> None:
    tokens, mask = _stream("011001110")
    starts, lengths, n_truncated, dropped = fit_conversations(tokens, mask, row_length=row_length, end_id=END)
    assert starts.tolist() == [0] and lengths.tolist() == [length] and n_truncated == truncated and dropped == 0


def test_fit_drops_a_conversation_whose_first_span_does_not_fit() -> None:
    tokens, mask = _stream("011001110", "01")
    starts, lengths, truncated, dropped = fit_conversations(tokens, mask, row_length=3, end_id=END)
    assert starts.tolist() == [10] and lengths.tolist() == [2] and truncated == 0 and dropped == 1


def test_pack_rows_is_best_fit_not_first_fit() -> None:
    assert pack_rows([12, 10, 9, 1], 20) == [[0], [1, 2, 3]]


def test_pack_rows_places_every_item_once_and_packs_tightly() -> None:
    lengths = np.random.default_rng(0).integers(1, 400, size=3000).tolist()
    rows = pack_rows(lengths, 1000)
    assert sorted(i for row in rows for i in row) == list(range(3000))
    assert all(sum(lengths[i] for i in row) <= 1000 for row in rows)
    assert len(rows) == math.ceil(sum(lengths) / 1000)
    assert pack_rows(lengths, 1000) == rows


@pytest.mark.parametrize("bad", [0, 1001])
def test_pack_rows_rejects_an_item_that_cannot_fit(bad: int) -> None:
    with pytest.raises(ValueError, match=rf"every length must be in \[1, row_length\], received: {bad}, row_length=1000"):
        pack_rows([5, bad], 1000)
