import json
import torch
import numpy as np

from pathlib import Path
from collections.abc import Iterable
from torch import Tensor
from torch.utils.data import Dataset
from data.board.encoding import BOARD_TOKENS, BOARD_VOCAB
from data.dataset import _MemmapTokens


BOARD_FORMAT = "board-value"


def value_bins(win_prob: Tensor, bins: int) -> Tensor:
    """Returns the index of the (uniform) bin over [0,1] that holds each probability (1.0 = last bin)"""

    return (win_prob * bins).long().clamp_(min=0, max=(bins - 1))


def bin_centers(bins: int) -> Tensor:
    """Returns the centers of 'bins' (uniform) bins over [0,1]"""

    return ((torch.arange(bins, dtype=torch.float64) + 0.5) / bins).float()


def write_board_split(out_dir: Path, split: str, chunks: Iterable[tuple[np.ndarray, np.ndarray]]) -> int:
    """
    Writes {split}_boards.bin and {split}_values.bin from chunks of (boards, values) in order.

    Returns the number of positions.
    """

    positions = 0
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"{split}_boards.bin", "wb") as f_boards, open(out_dir / f"{split}_values.bin", "wb") as f_values:
        for boards, values in chunks:
            if not (boards.ndim == 2 and boards.shape[1] == BOARD_TOKENS and values.shape == (len(boards),)):
                raise ValueError(f"chunks must be (n, {BOARD_TOKENS}) boards with n values, received: boards {boards.shape}, values {values.shape}")

            f_boards.write(np.ascontiguousarray(boards, dtype=np.uint8).tobytes())
            f_values.write(np.ascontiguousarray(values, dtype=np.float32).tobytes())

            positions += len(boards)

    return positions


def write_board_meta(
    out_dir: Path,
    *,
    source: str,
    train_positions: int,
    val_positions: int,
    value: str = "win probability for the side to move",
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
    Positions as (board tokens, value bin) pairs.

    Note: the target has shape (1,), a length-1 sequence, so batch_loss and dataloader_loss apply unchanged.
    """

    def __init__(
        self,
        boards: Tensor | _MemmapTokens,
        values: Tensor | _MemmapTokens,
        *,
        bins: int,
    ) -> None:
        super().__init__()

        if bins < 2:
            raise ValueError(f"bins must be >= 2, received: {bins}")
        if len(boards) != len(values) * BOARD_TOKENS:
            raise ValueError(f"boards must hold {BOARD_TOKENS} tokens per value, received: {len(boards)} tokens, {len(values)} values")
        if len(values) == 0:
            raise ValueError(f"values must hold at least one position, received: {len(values)}")

        self.boards = boards
        self.values = values
        self.bins = bins


    def __len__(self) -> int:
        return len(self.values)


    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        x = self.boards[index * BOARD_TOKENS : (index + 1) * BOARD_TOKENS].long()
        y = value_bins(self.values[index : index + 1], self.bins)
        
        return x, y


    @classmethod
    def from_dir(cls, data_dir: Path, split: str, *, bins: int) -> "BoardDataset":
        """Maps {split}_boards.bin and {split}_values.bin in data_dir lazily"""

        return cls(
            _MemmapTokens(data_dir / f"{split}_boards.bin", np.uint8),
            _MemmapTokens(data_dir / f"{split}_values.bin", np.float32),
            bins=bins
        )
