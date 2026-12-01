BOARD_TOKENS = 67
BOARD_VOCAB = 139

_PIECE_IDS = {"P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6, "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12}
_CASTLING_BITS = {"K": 1, "Q": 2, "k": 4, "q": 8}
_CASTLING_OFFSET = 13
_EP_OFFSET = 29
_HALFMOVE_OFFSET = 38
_MAX_HALFMOVE = 100


def _swap_color(piece: int) -> int:
    """Returns the same piece in the opposite color (empty stays empty)"""

    if piece == 0:
        return 0
    
    return piece + 6 if piece <= 6 else piece - 6


def encode_fen(fen: str) -> list[int]:
    """
    Returns the encoded fen as 67 token ids, seen from the side to move.
    The token ids are - squares a1,...,h8, then castling rights, then en-passant file, then halfmove clock.
    
    Note: if it is black's turn to move, the board is mirrored rank-wise and the colors are swapped.
    Note: halfmove clock is capped at 100 (50-move rule).
    """

    fields = fen.split()
    if len(fields) != 6:
        raise ValueError(f"A valid fen must have 6 fields, received: {fen!r}")
    placement, side, castling, ep, halfmove, _ = fields

    if side != "w" and side != "b":
        raise ValueError(f"A valid fen side must be either 'w' or 'b', received: {fen!r}")
    if castling != "-" and (not set(castling) <= set("KQkq") or len(set(castling)) != len(castling)):
        raise ValueError(f"A valid fen castling rights must be '-' or composed of distinct letters of 'K','Q','k','q', received: {fen!r}")
    if ep != "-" and not (len(ep) == 2 and ep[0] in "abcdefgh" and ep[1] in "36"):
        raise ValueError(f"A valid fen en-passant must be either '-' or a square on rank 3 or 6, received: {fen!r}")
    
    if not halfmove.isdecimal():
        raise ValueError(f"A valid fen halfmove must be a non-negative integer, received: {fen!r}")
    
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError(f"A valid fen must have 8 ranks, received: {fen!r}")
    
    squares = []
    for rank in reversed(ranks):
        total = 0
        for char in rank:
            if char in _PIECE_IDS.keys():
                total += 1
                squares.append(_PIECE_IDS[char])
            elif char in "12345678":
                total += int(char)
                squares += int(char)*[0]
            else:
                raise ValueError(f"A valid fen must have each rank contain only digits 1-8 and piece letters, received: {fen!r}")
        if total != 8:
            raise ValueError(f"A valid fen must have each rank cover only 8 squares, received: {fen!r}")
    if side == "b":
        squares = [_swap_color(squares[(7 - r) * 8 + f]) for r in range(8) for f in range(8)]
        castling = castling.swapcase()
    rights = 0 if castling == "-" else sum(_CASTLING_BITS[char] for char in castling)
    ep_file = 0 if ep == "-" else 1 + "abcdefgh".index(ep[0])
    
    return squares + [_CASTLING_OFFSET + rights, _EP_OFFSET + ep_file, _HALFMOVE_OFFSET + min(int(halfmove), _MAX_HALFMOVE)]
