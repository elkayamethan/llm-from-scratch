import random
from collections.abc import Sequence

import chess
import numpy as np
import torch

from architecture.models import ChessNet
from common.config.schemas import ChessConfig
from data.board import encode_fen

SPECIAL = [
    "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w Kq - 4 9",
    "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
    "k7/8/1K6/8/8/8/8/2Q5 w - - 37 60",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 99 70",
]
FIFTY_MOVES = "7k/8/8/8/8/8/8/R6K w - - 99 70"


def chess_fens(games: int, plies: int) -> list[str]:
    """FENs met in random legal games, both sides to move, plus positions with castling, en passant, mates and a long halfmove clock"""
    fens = list(SPECIAL)
    for seed in range(games):
        rng, board = random.Random(seed), chess.Board()
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            fens.append(board.fen())
            board.push(rng.choice(moves))
    return fens


def board_rows(fens: Sequence[str]) -> np.ndarray:
    return np.array([encode_fen(fen) for fen in fens], dtype=np.uint8).reshape(-1, 67)


def chess_cfg() -> ChessConfig:
    return ChessConfig(architecture="chess", context_length=67, embedding_dim=32, n_heads=4, n_transformer_layers=2,
                       ffn_dim=64, vocab_size=139, value_bins=15, attention_impl="manual")


def chess_model() -> ChessNet:
    """A tiny ChessNet with a random value head, so that positions score differently"""
    torch.manual_seed(0)
    model = ChessNet(chess_cfg())
    with torch.no_grad():
        model.value_head.weight.normal_()
    return model
