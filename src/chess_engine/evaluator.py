import torch

from torch import Tensor
from collections.abc import Sequence
from typing import Protocol
from architecture.models import ChessNet
from data.board import bin_centers, encode_fen, outcome_bins


class Evaluator(Protocol):
    """Scores positions: the win probability of the side to move in each FEN"""

    def __call__(self, fens: Sequence[str]) -> list[float]: ...


class ValueNetEvaluator:
    """
    Evaluator for a board value network, expected win probability over the bins.

    Note: puts the model in eval mode.
    """

    def __init__(self, model: ChessNet) -> None:
        self.model = model.eval()

        self.device = next(self.model.parameters()).device
        self.bin_centers = bin_centers(self.model.value_head.out_features).to(self.device)
        self.outcome_bins = outcome_bins(self.model.value_head.out_features).to(self.device)


    @torch.no_grad()
    def values(self, idx: Tensor) -> Tensor:
        """
        Returns the win probability for the side to move, for every position in idx, (n,67) token ids.

        Note: the win probability is the expected value over all bins.
        """

        return self.predict(idx)[0]


    @torch.no_grad()
    def predict(self, idx: Tensor) -> tuple[Tensor, Tensor]:
        """Returns (for the side to move in each position) the win probability (n,) and the loss/draw/win probabilities (n, 3)."""

        logits: Tensor = self.model(idx)
        probabilities = torch.softmax(logits.squeeze(dim=-2).float(), dim=-1)
        outcomes = probabilities[:, self.outcome_bins]

        return probabilities @ self.bin_centers, outcomes / outcomes.sum(dim=-1, keepdim=True)


    def __call__(self, fens: Sequence[str]) -> list[float]:
        """
        Returns the win probability for the side to move in every position.

        Note: the win probability is the expected value over all bins.
        """

        if len(fens) == 0:
            return []

        encoded_fens = [encode_fen(fen) for fen in fens]
        idx = torch.tensor(encoded_fens, device=self.device)

        return self.values(idx).tolist()
