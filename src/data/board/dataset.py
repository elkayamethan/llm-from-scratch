import json
import torch
import numpy as np

from pathlib import Path
from collections.abc import Iterable
from typing import Literal
from torch import Tensor
from torch.utils.data import Dataset
from data.board.encoding import BOARD_TOKENS, BOARD_VOCAB
from data.dataset import _MemmapTokens


BOARD_FORMAT = "board-value"

BoardLabels = Literal["values", "outcomes"]


def value_bins(win_prob: Tensor, bins: int) -> Tensor:
    """Returns the index of the (uniform) bin over [0,1] that holds each probability (1.0 = last bin)"""

    return (win_prob * bins).long().clamp_(min=0, max=(bins - 1))


def bin_centers(bins: int) -> Tensor:
    """Returns the centers of 'bins' (uniform) bins over [0,1]"""

    return ((torch.arange(bins, dtype=torch.float64) + 0.5) / bins).float()


def outcome_bins(bins: int) -> Tensor:
    """Returns the bins of a loss a draw and a win for the side to move"""

    return value_bins(torch.tensor([0.0, 0.5, 1.0]), bins)


def result_outcomes(results: np.ndarray) -> np.ndarray:
    """Returns game results (n,) as one-hot (n, 3)"""

    if not np.isin(results, (0.0, 0.5, 1.0)).all():
        raise ValueError(f"results must be 0, 0.5 or 1, received: {sorted(set(results.tolist()) - {0.0, 0.5, 1.0})[:5]}")

    return np.eye(3, dtype=np.float32)[(results * 2).astype(np.int64)]


def write_board_split(out_dir: Path, split: str, chunks: Iterable[tuple[np.ndarray, np.ndarray]], *, labels: BoardLabels = "values") -> int:
    """
    Writes {split}_boards.bin and {split}_{labels}.bin from chunks of (boards, labels) in order.

    Note: 'values' are (n,) win probabilities, 'outcomes' are (n, 3) loss, draw and win probabilities.

    Returns the number of positions.
    """

    positions = 0
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"{split}_boards.bin", "wb") as f_boards, open(out_dir / f"{split}_{labels}.bin", "wb") as f_labels:
        for boards, targets in chunks:
            expected = (len(boards),) if labels == "values" else (len(boards), 3)
            if not (boards.ndim == 2 and boards.shape[1] == BOARD_TOKENS and targets.shape == expected):
                raise ValueError(f"chunks must be (n, {BOARD_TOKENS}) boards with n {labels}, received: boards {boards.shape}, {labels} {targets.shape}")

            f_boards.write(np.ascontiguousarray(boards, dtype=np.uint8).tobytes())
            f_labels.write(np.ascontiguousarray(targets, dtype=np.float32).tobytes())

            positions += len(boards)

    return positions


def write_board_meta(
    out_dir: Path,
    *,
    source: str,
    train_positions: int,
    val_positions: int,
    value: str = "win probability for the side to move",
    labels: BoardLabels = "values",
    **details: object,
) -> dict:
    """
    Writes meta.json for a board-value dataset in out_dir, and returns it.

    Note: 'details' are written in addition to the fixed keys and shall not replace one.
    """

    meta: dict = {
        "format": BOARD_FORMAT,
        "source": source,
        "board_tokens": BOARD_TOKENS,
        "board_vocab": BOARD_VOCAB,
        "dtype": "uint8",
        "value": value,
        "value_dtype": "float32",
        "labels": labels,
        "train_positions": train_positions,
        "val_positions": val_positions,
    }

    clash = sorted(details.keys() & meta.keys())
    if clash:
        raise ValueError(f"details must not replace a fixed meta.json key, received: {clash}")
    meta |= details

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def load_board_meta(data_dir: Path) -> dict:
    """Returns the meta.json of a board-value dataset"""

    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"data_dir must contain meta.json, received: {data_dir}")

    meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != BOARD_FORMAT:
        raise ValueError(f"meta.json format must be '{BOARD_FORMAT}', received: {meta.get('format')}")

    return meta


class BoardDataset(Dataset):
    """
    Positions as (board tokens, target) pairs.

    Note: with labels='values' the target is a value bin of shape (1,), with labels='outcomes' its the probabilities of the bins (shape (1, bins)).
    """

    def __init__(
        self,
        boards: Tensor | _MemmapTokens,
        values: Tensor | _MemmapTokens,
        *,
        bins: int,
        labels: BoardLabels = "values",
    ) -> None:
        super().__init__()

        if bins < 2:
            raise ValueError(f"bins must be >= 2, received: {bins}")
        width = 1 if labels == "values" else 3
        if len(boards) * width != len(values) * BOARD_TOKENS:
            raise ValueError(f"boards must hold {BOARD_TOKENS} tokens per {'value' if width == 1 else '3 outcomes'}, received: {len(boards)} tokens, {len(values)} {labels}")
        if len(values) == 0:
            raise ValueError(f"values must hold at least one position, received: {len(values)}")

        self.boards = boards
        self.values = values
        self.bins = bins
        self.width = width
        self.outcome_bins = outcome_bins(bins)


    def __len__(self) -> int:
        return len(self.values) // self.width


    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        x = self.boards[index * BOARD_TOKENS : (index + 1) * BOARD_TOKENS].long()
        if self.width == 1:
            return x, value_bins(self.values[index : index + 1], self.bins)

        y = torch.zeros(1, self.bins)
        y[0, self.outcome_bins] = self.values[index * 3 : (index + 1) * 3]

        return x, y


    @classmethod
    def from_dir(cls, data_dir: Path, split: str, *, bins: int, labels: BoardLabels = "values") -> "BoardDataset":
        """Maps {split}_boards.bin and {split}_{labels}.bin in data_dir lazily"""

        return cls(
            _MemmapTokens(data_dir / f"{split}_boards.bin", np.uint8),
            _MemmapTokens(data_dir / f"{split}_{labels}.bin", np.float32),
            bins=bins,
            labels=labels,
        )
