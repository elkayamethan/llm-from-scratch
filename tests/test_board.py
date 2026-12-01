import pytest

from data.board import BOARD_TOKENS, BOARD_VOCAB, encode_fen

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_start_position_tokens() -> None:
    tokens = encode_fen(START)
    assert len(tokens) == BOARD_TOKENS == 67
    assert tokens[0:8] == [4, 2, 3, 5, 6, 3, 2, 4]
    assert tokens[8:16] == [1] * 8 and tokens[16:48] == [0] * 32 and tokens[48:56] == [7] * 8
    assert tokens[56:64] == [10, 8, 9, 11, 12, 9, 8, 10]
    assert tokens[64:] == [13 + 15, 29, 38]


def test_black_to_move_is_the_mirrored_white_position() -> None:
    after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b Kq e3 7 1"
    mirrored = "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w Qk e6 7 1"
    assert encode_fen(after_e4) == encode_fen(mirrored)
    assert encode_fen(after_e4)[64] == 13 + 2 + 4


def test_castling_en_passant_and_halfmove_ids() -> None:
    fen = "4k3/8/8/3pP3/8/8/8/R3K2R w Q d6 150 40"
    tokens = encode_fen(fen)
    assert tokens[64:] == [13 + 2, 29 + 4, 38 + 100]
    assert max(tokens) < BOARD_VOCAB == 139


@pytest.mark.parametrize("fen", [
    "8/8/8/8/8/8/8/8 w - - 0",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",
    "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KX - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e4 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - -1 1",
    "rnbqkbnr/ppppxppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
])
def test_rejects_malformed_fens(fen: str) -> None:
    with pytest.raises(ValueError, match="fen"):
        encode_fen(fen)
