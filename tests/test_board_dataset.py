import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from data.board import (BoardDataset, bin_centers, encode_fen, load_board_meta, outcome_bins, result_outcomes, value_bins, write_board_meta,
                        write_board_split)

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 3 30",
    "8/8/8/4k3/8/8/4K3/8 b - - 99 80",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 20",
]
PROBS = [0.5, 0.48, 1.0, 0.0, 0.73]


def test_meta_records_details_but_keeps_its_fixed_keys(tmp_path: Path) -> None:
    meta = write_board_meta(tmp_path, source="unit", train_positions=4, val_positions=5, value="game result", months=["2025-01"])
    assert meta["format"] == "board-value" and meta["board_tokens"] == 67 and meta["board_vocab"] == 139
    assert meta["dtype"] == "uint8" and meta["value_dtype"] == "float32"
    assert meta["train_positions"] == 4 and meta["val_positions"] == 5
    assert meta["value"] == "game result" and meta["months"] == ["2025-01"] and load_board_meta(tmp_path) == meta
    with pytest.raises(ValueError, match=r"details must not replace a fixed meta.json key, received: \['format'\]"):
        write_board_meta(tmp_path, source="unit", train_positions=1, val_positions=0, format="tokens")


def test_value_bins_and_centers() -> None:
    p = torch.tensor([0.0, 0.5, 0.999, 1.0, 0.3])
    assert value_bins(p, 127).tolist() == [0, 63, 126, 126, 38]
    centers = bin_centers(4)
    assert centers.tolist() == [0.125, 0.375, 0.625, 0.875] and centers.mean().item() == 0.5


def test_an_odd_bin_count_mirrors_under_the_side_to_move_flip() -> None:
    p = torch.tensor([0.0, 0.5, 1.0, 0.3, 0.123, 0.875])
    assert torch.equal(value_bins(1 - p, 127), 126 - value_bins(p, 127))
    assert bin_centers(127)[63].item() == 0.5 and torch.allclose(bin_centers(127).flip(0), 1 - bin_centers(127))
    draw = torch.tensor([0.5])
    assert value_bins(draw, 128).item() == 64 != 127 - value_bins(1 - draw, 128).item()


def test_board_dataset_items_and_loader_shapes(tmp_path: Path) -> None:
    data = tmp_path / "data"
    boards = np.array([encode_fen(f) for f in FENS], dtype=np.uint8)
    assert write_board_split(data, "train", [(boards[:2], np.array(PROBS[:2])), (boards[2:], np.array(PROBS[2:]))]) == 5
    write_board_meta(data, source="unit", train_positions=5, val_positions=0)
    ds = BoardDataset.from_dir(data, "train", bins=127)
    x, y = ds[2]
    assert len(ds) == 5 and x.dtype == torch.long and x.tolist() == encode_fen(FENS[2]) and y.tolist() == [126]
    xb, yb = next(iter(DataLoader(ds, batch_size=4)))
    assert xb.shape == (4, 67) and yb.shape == (4, 1) and yb[:, 0].tolist() == [63, 60, 126, 0]


def test_board_dataset_and_meta_reject_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="67 tokens per value"):
        BoardDataset(torch.zeros(67 * 2, dtype=torch.uint8), torch.zeros(3), bins=127)
    with pytest.raises(ValueError, match="bins must be >= 2, received: 1"):
        BoardDataset(torch.zeros(67, dtype=torch.uint8), torch.zeros(1), bins=1)
    with pytest.raises(ValueError, match="values must hold at least one position, received: 0"):
        BoardDataset(torch.zeros(0, dtype=torch.uint8), torch.zeros(0), bins=127)
    for boards, values in [(np.zeros((2, 66)), np.zeros(2)), (np.zeros((2, 67)), np.zeros(3)), (np.zeros(134), np.zeros(2))]:
        with pytest.raises(ValueError, match=r"chunks must be \(n, 67\) boards with n values"):
            write_board_split(tmp_path / "data", "train", [(boards, values)])
    (tmp_path / "meta.json").write_text(json.dumps({"format": "tokens"}))
    with pytest.raises(ValueError, match="format must be 'board-value'"):
        load_board_meta(tmp_path)


def test_results_become_loss_draw_win_outcomes() -> None:
    assert outcome_bins(127).tolist() == [0, 63, 126] and outcome_bins(15).tolist() == [0, 7, 14]
    outcomes = result_outcomes(np.array([1.0, 0.0, 0.5], dtype=np.float32))
    assert outcomes.dtype == np.float32 and outcomes.tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    with pytest.raises(ValueError, match=r"results must be 0, 0.5 or 1, received: \[0.25\]"):
        result_outcomes(np.array([1.0, 0.25]))


def test_outcome_labels_are_read_as_probabilities_over_the_bins(tmp_path: Path) -> None:
    boards = np.array([encode_fen(f) for f in FENS], dtype=np.uint8)
    outcomes = np.array([[0.2, 0.3, 0.5], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0.6, 0.1, 0.3]], dtype=np.float32)
    assert write_board_split(tmp_path, "train", [(boards[:2], outcomes[:2]), (boards[2:], outcomes[2:])], labels="outcomes") == 5
    assert write_board_meta(tmp_path, source="unit", train_positions=5, val_positions=0, labels="outcomes")["labels"] == "outcomes"
    assert (tmp_path / "train_outcomes.bin").stat().st_size == 5 * 3 * 4 and not (tmp_path / "train_values.bin").exists()
    ds = BoardDataset.from_dir(tmp_path, "train", bins=127, labels="outcomes")
    xb, yb = next(iter(DataLoader(ds, batch_size=5)))
    assert len(ds) == 5 and np.array_equal(xb.numpy(), boards) and yb.shape == (5, 1, 127) and yb.dtype == torch.float32
    assert np.array_equal(yb[:, 0, [0, 63, 126]].numpy(), outcomes) and torch.allclose(yb.sum(-1), torch.ones(5, 1))
    with pytest.raises(ValueError, match="67 tokens per 3 outcomes"):
        BoardDataset(torch.zeros(67 * 2, dtype=torch.uint8), torch.zeros(7), bins=127, labels="outcomes")
    with pytest.raises(ValueError, match=r"chunks must be \(n, 67\) boards with n outcomes"):
        write_board_split(tmp_path, "train", [(boards, outcomes[:, 0])], labels="outcomes")
