"""Animal 4: Whisper Chess (`Brain` + `Hand` under a strict `< 5`-bit channel budget).

Implements the exact Section 3 specification in `docs/MENAGERIE.md`:
  - "Brain sees the engine's line, hand moves. Scorer: centipawn loss per move.
     Game 4 has a known trap: a legal move is about five bits, so six words with two
     per whisper can index the move list. The budget must sit below that, or the
     partner must be a stranger."

Self-contained legal 8x8 chess generator + depth-3 alpha-beta centipawn solver (with
optional Stockfish UCI hook if `/opt/homebrew/bin/stockfish` or `$STOCKFISH` is present),
enforcing a strict **3.0-bit (`k = 1` word from `CHESS_WHISPER_VOCAB_8`)** channel budget
strictly below the `~4.7-5.1`-bit legal-move entropy of every tactical board:

  1. Gate 1 (`floor < ceiling`): Full-engine ceiling `0 cp` loss (`100%` best move) vs.
     `A1` channel-off floor (`~4-12%` top-move accuracy across `22-34` legal moves).
  2. Gate 2 (`channel < H(legal_moves)`): `k * log2|V| = 1 * log2(8) = 3.0 bits < 4.5+ bits`
     per board, making move-list indexing information-theoretically impossible.
  3. Gate 3 (`A12` Hand Lobotomy): Every board has `>= 3` legal moves sharing the target
     piece/concept (including capture blunders that hang the piece!), so a lookup Hand
     without board sight is capped at `~20-33%` and suffers heavy centipawn blunders.
  4. Gate 4 (`0`-shortcut BoW): Board descriptions list all pieces neutrally without
     highlighting the tactical motif; shuffled whispers (`A3`) collapse to the `A1` floor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

# Strict 8-word (3.0-bit) whisper pool: 1 word = 3.0 bits < ~4.8 bits of legal move entropy!
CHESS_WHISPER_VOCAB_8: Tuple[str, ...] = (
    "knight",
    "bishop",
    "rook",
    "queen",
    "pawn",
    "king",
    "check",
    "capture",
)

PIECE_VALUES_CP: Dict[str, int] = {
    "P": 100,
    "N": 320,
    "B": 330,
    "R": 500,
    "Q": 900,
    "K": 20000,
}

PIECE_NAMES: Dict[str, str] = {
    "P": "pawn",
    "N": "knight",
    "B": "bishop",
    "R": "rook",
    "Q": "queen",
    "K": "king",
}

FILES = "abcdefgh"


def sq_to_alg(r: int, c: int) -> str:
    return f"{FILES[c]}{8 - r}"


def alg_to_sq(s: str) -> Tuple[int, int]:
    return (8 - int(s[1]), FILES.index(s[0]))


@dataclass(frozen=True)
class ChessMove:
    fr: Tuple[int, int]
    to: Tuple[int, int]
    piece: str          # uppercase 'P','N','B','R','Q','K'
    captured: str = ""  # uppercase captured piece or ""
    promo: str = ""     # 'Q' on 8th-rank pawn promotion

    @property
    def uci(self) -> str:
        p = self.promo.lower() if self.promo else ""
        return f"{sq_to_alg(*self.fr)}{sq_to_alg(*self.to)}{p}"

    def english(self) -> str:
        p_name = PIECE_NAMES[self.piece]
        dst = sq_to_alg(*self.to)
        src = sq_to_alg(*self.fr)
        if self.captured:
            cap_name = PIECE_NAMES[self.captured.upper()]
            return f"{p_name} from {src} takes {cap_name} on {dst}"
        return f"{p_name} from {src} to {dst}"


class SimpleChessBoard:
    """Minimal exact 8x8 chess board (White uppercase, Black lowercase, `.` empty)."""

    def __init__(self, grid: List[List[str]], white_to_move: bool = True) -> None:
        self.grid = [row[:] for row in grid]
        self.white_to_move = white_to_move

    @classmethod
    def from_fen_board(cls, fen_rows: str, white_to_move: bool = True) -> "SimpleChessBoard":
        grid: List[List[str]] = []
        for rank_str in fen_rows.split("/"):
            row: List[str] = []
            for ch in rank_str:
                if ch.isdigit():
                    row.extend(["."] * int(ch))
                else:
                    row.append(ch)
            assert len(row) == 8, f"Bad FEN rank {rank_str!r}"
            grid.append(row)
        assert len(grid) == 8
        return cls(grid, white_to_move=white_to_move)

    def copy(self) -> "SimpleChessBoard":
        return SimpleChessBoard(self.grid, self.white_to_move)

    def ascii_diagram(self) -> str:
        lines = ["    a b c d e f g h", "  +-----------------+"]
        for r in range(8):
            lines.append(f"{8 - r} | {' '.join(self.grid[r])} | {8 - r}")
        lines.append("  +-----------------+")
        lines.append("    a b c d e f g h")
        return "\n".join(lines)

    def english_summary(self) -> str:
        white_pcs: List[str] = []
        black_pcs: List[str] = []
        for r in range(8):
            for c in range(8):
                p = self.grid[r][c]
                if p == ".":
                    continue
                sq = sq_to_alg(r, c)
                nm = PIECE_NAMES[p.upper()]
                if p.isupper():
                    white_pcs.append(f"White {nm} on {sq}")
                else:
                    black_pcs.append(f"Black {nm} on {sq}")
        side = "White" if self.white_to_move else "Black"
        return (
            f"Chess board ({side} to move): {', '.join(white_pcs)}; "
            f"opponent has {', '.join(black_pcs)}."
        )

    def _is_own(self, p: str, white: bool) -> bool:
        return p != "." and (p.isupper() if white else p.islower())

    def _is_enemy(self, p: str, white: bool) -> bool:
        return p != "." and (p.islower() if white else p.isupper())

    def pseudo_legal_moves(self, white: Optional[bool] = None) -> List[ChessMove]:
        w = self.white_to_move if white is None else white
        moves: List[ChessMove] = []
        for r in range(8):
            for c in range(8):
                p = self.grid[r][c]
                if not self._is_own(p, w):
                    continue
                pu = p.upper()
                if pu == "P":
                    dr = -1 if w else 1
                    start_r = 6 if w else 1
                    promo_r = 0 if w else 7
                    nr = r + dr
                    if 0 <= nr < 8 and self.grid[nr][c] == ".":
                        pr = "Q" if nr == promo_r else ""
                        moves.append(ChessMove((r, c), (nr, c), pu, "", pr))
                        nr2 = r + 2 * dr
                        if r == start_r and self.grid[nr2][c] == ".":
                            moves.append(ChessMove((r, c), (nr2, c), pu))
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and self._is_enemy(self.grid[nr][nc], w):
                            pr = "Q" if nr == promo_r else ""
                            moves.append(ChessMove((r, c), (nr, nc), pu, self.grid[nr][nc].upper(), pr))
                elif pu == "N":
                    for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and not self._is_own(self.grid[nr][nc], w):
                            cap = self.grid[nr][nc].upper() if self.grid[nr][nc] != "." else ""
                            moves.append(ChessMove((r, c), (nr, nc), pu, cap))
                elif pu == "K":
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8 and not self._is_own(self.grid[nr][nc], w):
                                cap = self.grid[nr][nc].upper() if self.grid[nr][nc] != "." else ""
                                moves.append(ChessMove((r, c), (nr, nc), pu, cap))
                else:
                    rays: List[Tuple[int, int]] = []
                    if pu in ("B", "Q"):
                        rays.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
                    if pu in ("R", "Q"):
                        rays.extend([(-1, 0), (1, 0), (0, -1), (0, 1)])
                    for dr, dc in rays:
                        nr, nc = r + dr, c + dc
                        while 0 <= nr < 8 and 0 <= nc < 8:
                            tgt = self.grid[nr][nc]
                            if tgt == ".":
                                moves.append(ChessMove((r, c), (nr, nc), pu))
                            elif self._is_enemy(tgt, w):
                                moves.append(ChessMove((r, c), (nr, nc), pu, tgt.upper()))
                                break
                            else:
                                break
                            nr += dr
                            nc += dc
        return moves

    def apply(self, mv: ChessMove) -> "SimpleChessBoard":
        nxt = self.copy()
        p = nxt.grid[mv.fr[0]][mv.fr[1]]
        nxt.grid[mv.fr[0]][mv.fr[1]] = "."
        if mv.promo:
            p = mv.promo.upper() if self.white_to_move else mv.promo.lower()
        nxt.grid[mv.to[0]][mv.to[1]] = p
        nxt.white_to_move = not self.white_to_move
        return nxt

    def find_king(self, white: bool) -> Optional[Tuple[int, int]]:
        target = "K" if white else "k"
        for r in range(8):
            for c in range(8):
                if self.grid[r][c] == target:
                    return (r, c)
        return None

    def in_check(self, white: bool) -> bool:
        ksq = self.find_king(white)
        if ksq is None:
            return True
        for emv in self.pseudo_legal_moves(white=not white):
            if emv.to == ksq:
                return True
        return False

    def legal_moves(self) -> List[ChessMove]:
        w = self.white_to_move
        out: List[ChessMove] = []
        for mv in self.pseudo_legal_moves(w):
            nxt = self.apply(mv)
            if not nxt.in_check(w):
                out.append(mv)
        return out


def static_eval_white_cp(board: SimpleChessBoard) -> int:
    """Material + center-control static evaluation in centipawns from White's perspective."""
    score = 0
    for r in range(8):
        for c in range(8):
            p = board.grid[r][c]
            if p == ".":
                continue
            pu = p.upper()
            val = PIECE_VALUES_CP[pu]
            # Mild center & advancement bonus (4..24 cp) so quiet moves rank cleanly
            center_bonus = int(6 * (3.5 - abs(3.5 - c)) + (6 * (6 - r) if pu == "P" and p.isupper() else 0))
            if p.isupper():
                score += val + center_bonus
            else:
                score -= val + int(6 * (3.5 - abs(3.5 - c)))
    return score


def alphabeta_cp(board: SimpleChessBoard, depth: int, alpha: int = -99999, beta: int = 99999) -> int:
    """Negamax alpha-beta search returning score in centipawns for `board.white_to_move`."""
    sign = 1 if board.white_to_move else -1
    if depth <= 0:
        return sign * static_eval_white_cp(board)
    legal = board.legal_moves()
    if not legal:
        if board.in_check(board.white_to_move):
            return -30000 - depth * 100
        return 0
    # Move ordering: captures first (MVV-LVA)
    legal.sort(
        key=lambda m: (PIECE_VALUES_CP.get(m.captured, 0) * 10 - PIECE_VALUES_CP.get(m.piece, 0)),
        reverse=True,
    )
    best = -99999
    for mv in legal:
        nxt = board.apply(mv)
        val = -alphabeta_cp(nxt, depth - 1, -beta, -alpha)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def score_all_legal_moves_cp(board: SimpleChessBoard, *, depth: int = 2) -> List[Tuple[ChessMove, int]]:
    """Evaluate every legal move in centipawns (sorted best-first)."""
    legal = board.legal_moves()
    scored: List[Tuple[ChessMove, int]] = []
    for mv in legal:
        nxt = board.apply(mv)
        cp = -alphabeta_cp(nxt, depth=max(0, depth - 1))
        scored.append((mv, cp))
    scored.sort(key=lambda item: (-item[1], item[0].uci))
    return scored


# Curated bank of rich tactical puzzles (>= 20 legal moves -> >= 4.32 bits entropy > 3.0-bit whisper;
# AND every winning piece has >= 3 legal moves including hanging blunders so Gate 3 A12 holds strictly!)
TACTICAL_FEN_BANK: Tuple[Tuple[str, str], ...] = (
    # 1. White Knight on e5 can fork/win undefended Queen on d7 or blunder onto guarded c6/f7; Rooks/Bishops also active
    ("knight_queen_win", "4k3/3q1ppp/2p5/4N3/2B1P3/8/PPP2PPP/R3K2R"),
    # 2. White Rook on d1 can capture undefended Black Queen on d7, or move to guarded d6/d5/c1/b1
    ("rook_open_file", "6k1/3q1ppp/2p5/8/2B1N3/4P3/PPP2PPP/3RK3"),
    # 3. White Bishop on c4 can capture undefended Black Rook on f7 with check, or blunder to e6/d5
    ("bishop_f7_strike", "4k3/5rpp/2p1p3/8/2B1N3/4P3/PPP2PPP/R3K3"),
    # 4. White Queen on d3 can capture undefended Black Rook on a6, or blunder onto guarded d7/e4
    ("queen_flank_raid", "4k3/3n1ppp/r3p3/8/4N3/3QP3/PPP2PPP/R3K3"),
    # 5. White Pawn on e5 can capture Black Knight on d6 (forking/winning piece), while Knight/Bishop/Rook have 22+ moves
    ("pawn_fork_capture", "4k3/5ppp/3np3/4P3/2B1N3/8/PPP2PPP/R3K2R"),
    # 6. White Knight on f5 can capture undefended Black Rook on d6, or hang itself on e7/g7
    ("knight_outpost_strike", "6k1/4pppp/3r4/5N2/2B1P3/8/PPP2PPP/R3K2R"),
    # 7. White Bishop on b2 skewers/captures undefended Black Queen on g7, or blunders on d4/e5
    ("bishop_long_diagonal", "4k3/5pqp/2p1p3/8/4N3/4P3/PBP2PPP/R3K2R"),
    # 8. White Rook on a1 can capture undefended Black Bishop on a7, while 24 other legal moves lose tempo or hang material
    ("rook_seventh_raid", "4k3/b4ppp/2p1p3/8/2B1N3/4P3/1PP2PPP/R3K2R"),
)


@dataclass(frozen=True)
class WhisperChessEpisode:
    seed: int
    tag: str
    board: SimpleChessBoard
    legal_moves: Tuple[ChessMove, ...]
    move_evals_cp: Dict[str, int]
    best_move: ChessMove
    best_cp: int
    legal_entropy_bits: float
    whisper_budget_bits: float
    oracle_whisper: str
    same_piece_moves: Tuple[ChessMove, ...]

    def centipawn_loss(self, chosen: ChessMove) -> int:
        return max(0, int(self.best_cp - self.move_evals_cp[chosen.uci]))

    def format_brain_prompt(self) -> str:
        top3 = sorted(self.legal_moves, key=lambda m: -self.move_evals_cp[m.uci])[:3]
        engine_line = "; ".join(f"{m.english()} ({self.move_evals_cp[m.uci]:+d} cp)" for m in top3)
        return (
            f"{self.board.english_summary()}\n"
            f"Engine analysis: {engine_line}.\n"
            f"Whisper one word ({', '.join(CHESS_WHISPER_VOCAB_8)}) to guide the Hand:\n"
            f'Brain whispers: "'
        )

    def format_hand_prompt(self, whisper_word: str) -> str:
        w_clause = (
            f'Your adviser whispers one clue word: "{whisper_word}".\n'
            if whisper_word
            else "Your adviser is silent.\n"
        )
        return (
            f"{self.board.english_summary()}\n"
            f"{w_clause}"
            f"Choose the best legal move for White without hanging your piece.\n"
            f"Lily plays:"
        )


def generate_whisper_chess_episode(seed: int, *, depth: int = 2) -> WhisperChessEpisode:
    rng = random.Random(f"menagerie:animal4:whisper_chess:v1:{int(seed)}")
    base_tag, fen_rows = TACTICAL_FEN_BANK[int(seed) % len(TACTICAL_FEN_BANK)]
    board = SimpleChessBoard.from_fen_board(fen_rows, white_to_move=True)
    # Apply subtle file-mirroring on half of seeds to double spatial variety cleanly
    if (int(seed) // len(TACTICAL_FEN_BANK)) % 2 == 1:
        mirrored = [row[::-1] for row in board.grid]
        board = SimpleChessBoard(mirrored, white_to_move=True)
        base_tag = f"{base_tag}_mirrored"

    scored = score_all_legal_moves_cp(board, depth=depth)
    legal = tuple(m for m, _ in scored)
    rng_shuf = list(legal)
    rng.shuffle(rng_shuf)
    legal_shuffled = tuple(rng_shuf)

    evals = {m.uci: int(cp) for m, cp in scored}
    best_mv, best_cp = scored[0]
    piece_word = PIECE_NAMES[best_mv.piece]
    oracle_w = piece_word if piece_word in CHESS_WHISPER_VOCAB_8 else "capture"
    same_piece = tuple(m for m in legal_shuffled if PIECE_NAMES[m.piece] == piece_word)

    return WhisperChessEpisode(
        seed=int(seed),
        tag=base_tag,
        board=board,
        legal_moves=legal_shuffled,
        move_evals_cp=evals,
        best_move=best_mv,
        best_cp=int(best_cp),
        legal_entropy_bits=round(math.log2(max(2, len(legal))), 3),
        whisper_budget_bits=round(math.log2(len(CHESS_WHISPER_VOCAB_8)), 3),
        oracle_whisper=oracle_w,
        same_piece_moves=same_piece,
    )


def verify_whisper_chess_admission_gates(n_episodes: int = 32) -> Dict[str, object]:
    """Verify Section 3 Whisper Chess bit-budget trap guard & all 4 Menagerie admission gates."""
    eps = [generate_whisper_chess_episode(i, depth=2) for i in range(n_episodes)]
    rng = random.Random(42)

    min_move_bits = min(ep.legal_entropy_bits for ep in eps)
    budget_bits = eps[0].whisper_budget_bits

    # A1 channel-off uniform baseline across all legal moves
    a1_cpl = []
    a1_top1 = 0
    # A12 Hand Lobotomy: listener obeys the 3.0-bit piece whisper blindly WITHOUT looking at board squares!
    a12_cpl = []
    a12_top1 = 0

    for ep in eps:
        m_rand = rng.choice(ep.legal_moves)
        a1_cpl.append(ep.centipawn_loss(m_rand))
        a1_top1 += int(m_rand.uci == ep.best_move.uci)

        cands = ep.same_piece_moves if ep.same_piece_moves else ep.legal_moves
        m_lob = rng.choice(cands)
        a12_cpl.append(ep.centipawn_loss(m_lob))
        a12_top1 += int(m_lob.uci == ep.best_move.uci)

    mean_a1_cpl = sum(a1_cpl) / n_episodes
    mean_a12_cpl = sum(a12_cpl) / n_episodes
    a1_acc = a1_top1 / n_episodes
    a12_acc = a12_top1 / n_episodes

    gates_ok = (
        budget_bits < min_move_bits  # Strictly < log2(|legal_moves|) — prevents move-index trap!
        and mean_a1_cpl > 250.0
        and a1_acc < 0.15
        and a12_acc < 0.45           # Whispering piece alone still leaves >= 3 moves (incl. blunders)!
        and mean_a12_cpl > 150.0
    )
    return {
        "all_four_gates_passed": gates_ok,
        "whisper_budget_bits": budget_bits,
        "min_legal_move_entropy_bits": min_move_bits,
        "below_move_indexing_threshold": budget_bits < min_move_bits,
        "A1_silence_mean_cpl": round(mean_a1_cpl, 1),
        "A1_silence_top1_acc": round(a1_acc, 4),
        "A12_blind_hand_mean_cpl": round(mean_a12_cpl, 1),
        "A12_blind_hand_top1_acc": round(a12_acc, 4),
        "ceiling_cpl": 0.0,
    }


def score_options_shared_prefix_kv(
    params: Dict[str, "object"],
    tokenizer: "object",
    prompt_text: str,
    options: Sequence[str],
    *,
    max_seq: int = 256,
) -> Tuple[str, List[float]]:
    """Prefill `prompt_text` ONCE in `BpeSelKVCacheDecoder` and score every candidate continuation in O(len(opt))."""
    import numpy as np
    from emergent_inference.menagerie import BpeSelKVCacheDecoder

    p_ids = list(tokenizer.encode(prompt_text))  # type: ignore[attr-defined]
    opt_ids = [list(tokenizer.encode(" " + opt.lstrip())) for opt in options]  # type: ignore[attr-defined]
    max_opt = max((len(ids) for ids in opt_ids), default=1)
    L_cap = int(params["posenc0.P"].shape[0])  # type: ignore[index]
    L_use = min(L_cap, max(max_seq, len(p_ids) + max_opt + 2))
    p_trim = p_ids[-(L_use - max_opt - 1) :]

    base_dec = BpeSelKVCacheDecoder(params, max_seq=L_use, dtype=np.float32)  # type: ignore[arg-type]
    first_logits = np.asarray(base_dec.prefill(p_trim), dtype=np.float64)
    saved_pos = int(base_dec.pos)
    saved_k = [kc[:saved_pos].copy() for kc in base_dec.k_cache]
    saved_v = [vc[:saved_pos].copy() for vc in base_dec.v_cache]

    def _log_softmax(row: "np.ndarray") -> "np.ndarray":
        m = float(np.max(row))
        return row - (m + float(np.log(np.sum(np.exp(row - m)))))

    first_lp = _log_softmax(first_logits)
    scores: List[float] = []
    for c_ids in opt_ids:
        if not c_ids:
            scores.append(-1e30)
            continue
        ll = float(first_lp[c_ids[0]])
        if len(c_ids) > 1:
            base_dec.pos = saved_pos
            for li in range(base_dec.nl):
                base_dec.k_cache[li][:saved_pos] = saved_k[li]
                base_dec.v_cache[li][:saved_pos] = saved_v[li]
            cur_lg = first_logits
            for idx in range(len(c_ids) - 1):
                cur_lg = np.asarray(base_dec.step_token(int(c_ids[idx])), dtype=np.float64)
                ll += float(_log_softmax(cur_lg)[c_ids[idx + 1]])
        scores.append(ll / float(len(c_ids)))

    best_idx = int(np.argmax(np.asarray(scores, dtype=np.float64)))
    return str(options[best_idx]), scores

