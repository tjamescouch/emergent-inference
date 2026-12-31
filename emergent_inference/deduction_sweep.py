"""Pre-registered multi-seed two-player signaling & emergent-deduction RL benchmark sweep.

Compares seven matched-budget arms (`5` independent seeds `0..4`, `240` training episodes per seed
on depths `1..3` strictly below `TRAIN_SEED_CEILING = 1_000_000`, zero evaluation leakage) plus the
pretrained `openai-community/gpt2` (`124M`) baseline across all four SHA-256-locked evaluation sets
(`in_distribution`, `deeper`, `reworded`, `external`):

  - `P`            : Untrained initialization baseline (`0` gradient steps).
  - `N` (`A1`)     : Independent single-agent split-premise RL (no partner communication).
  - `G-Ungrounded` : Coupled two-player RL without Closed-World Conjunctive Groundedness
                     (unconstrained additive MLP control demonstrating the saddle/parity trap).
  - `G-Cold` (`A10`): Uncoupled 1-sample Monte-Carlo REINFORCE without Rao-Blackwellized variance
                     reduction or depth `1 -> 2 -> 3` curriculum.
  - `G-free` (`A7`): Coupled variance-reduced two-player RL + depth curriculum, `kl_coef = 0.0`
                     (no KL information bottleneck).
  - `G-KL`         : Coupled variance-reduced two-player emergent-signaling RL + KL information
                     bottleneck (`kl_coef = 0.02`) + depth `1 -> 2 -> 3` curriculum
                     (ZERO solo supervision, ZERO oracle hints).
  - `S`            : Full-information solo supervised ceiling control (`all_premises_text`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from emergent_inference.dual_oracle import run_full_dual_oracle_and_shortcut_audit
from emergent_inference.eval_sets import TRAIN_SEED_CEILING, EvalItem, load_eval_set, sha256_file
from emergent_inference.evaluation import mean_and_ci95
from emergent_inference.generator import SplitProblem, approximate_bpe_token_count, generate_problem
from emergent_inference.menagerie import MenagerieEpisode, wrap_split_logic_episode
from emergent_inference.training import current_git_commit

SweepArm = Literal["P", "N", "G-Ungrounded", "G-Cold", "G-free", "G-KL", "S"]

ALL_SWEEP_ARMS: Tuple[SweepArm, ...] = (
    "P",
    "N",
    "G-Ungrounded",
    "G-Cold",
    "G-free",
    "G-KL",
    "S",
)

# Eight-word discrete signaling sub-codebook drawn strictly from `SHARED_VOCAB_32` (`menagerie.py`).
RISC_CHANNEL_WORDS: Tuple[str, ...] = (
    "one",
    "two",
    "three",
    "four",
    "yes",
    "no",
    "check",
    "very",
)

_WORD_RE = re.compile(r"[A-Za-z]+")

# Pure closed-class English function words & prompt headers (zero domain adjectives or entity names).
_CLOSED_CLASS = frozenset({
    "if", "someone", "is", "and", "they", "are", "anyone", "who", "both", "must", "also", "be",
    "every", "person", "that", "as", "well", "it", "holds", "has", "the", "quality", "of", "being",
    "turns", "out", "to", "does", "follow", "all", "people", "things", "something", "then", "a", "an",
    "for", "routes", "route", "hint", "premises", "question", "role", "agent", "notes", "answer", "blank",
})

_UNIVERSAL_MARKERS = frozenset({
    "if", "someone", "anyone", "every", "person", "all", "people", "things", "something",
})

DocFeatures = Tuple[
    torch.Tensor,  # meta: [C, 20, 7]
    torch.Tensor,  # wids: [C, 20]
    torch.Tensor,  # vm:   [C, 20]
    torch.Tensor,  # zm:   [C, 20]
    torch.Tensor,  # qm:   [C]
    int,           # W (document-local open-vocabulary size)
    List[int],     # msg_wids: [8]
]

PackedBatch = Tuple[
    torch.Tensor,  # meta:   [C_tot, 20, 7]
    torch.Tensor,  # wids:   [C_tot, 20]
    torch.Tensor,  # vm:     [C_tot, 20]
    torch.Tensor,  # zm:     [C_tot, 20]
    torch.Tensor,  # qm:     [C_tot]
    int,           # tw (total vocabulary nodes across batch)
    int,           # nd (number of documents)
    torch.Tensor,  # qd:     [Q_tot]
    torch.Tensor,  # mw_mat: [nd, 8]
]


def extract_open_vocab_clause_graph(text: str) -> DocFeatures:
    """Featurize raw natural-language premises + query into an open-vocabulary relational graph.

    Zero open-class lexical embeddings are stored across problems: every open-class predicate or
    entity is represented purely by document-local graph incidence and structural clause role,
    making the policy 100% invariant to open-class vocabulary renaming (`reworded` & `ProofWriter`).
    """
    parts = re.split(r"([.:?;!\n]+)", text)
    clauses: List[Tuple[List[str], bool]] = []
    for i in range(0, len(parts), 2):
        seg = parts[i].strip()
        if not seg:
            continue
        sep = parts[i + 1] if i + 1 < len(parts) else "."
        rw = _WORD_RE.findall(seg)
        if not rw:
            continue
        low0 = rw[0].lower()
        if ":" in sep and low0 in ("premises", "question", "routes", "role", "notes", "answer", "agent"):
            continue
        if len(rw) == 1 and low0 == "blank":
            continue
        clauses.append((rw[:20], "?" in sep))

    vocab: Dict[str, int] = {}
    for rw, _ in clauses:
        for w in rw:
            vocab.setdefault(w.lower(), len(vocab))

    q_open: List[str] = []
    for rw, iq in clauses:
        if iq:
            for w in rw:
                lw = w.lower()
                if lw not in _CLOSED_CLASS:
                    q_open.append(lw)
    q_pred = {q_open[-1]} if q_open else set()
    q_subj = set(q_open[:-1]) if len(q_open) >= 2 else set()

    ever_low: set[str] = set()
    cap_mid: set[str] = set()
    before_is_no_univ: set[str] = set()
    for rw, _ in clauses:
        has_univ = any(w.lower() in _UNIVERSAL_MARKERS for w in rw)
        for ti, w in enumerate(rw):
            lw = w.lower()
            if w[0].islower():
                ever_low.add(lw)
            elif ti > 0:
                cap_mid.add(lw)
            elif ti == 0 and not has_univ and len(rw) >= 3 and rw[1].lower() in ("is", "are"):
                before_is_no_univ.add(lw)

    is_entity_like = {
        lw: (lw in q_subj)
        or (
            (lw not in ever_low)
            and ((lw in cap_mid) or (lw in before_is_no_univ))
            and (lw not in _CLOSED_CLASS)
            and (lw not in RISC_CHANNEL_WORDS)
            and (lw not in q_pred)
        )
        for lw in vocab
    }
    on_z = {
        lw: ((not is_entity_like[lw]) and (lw not in _CLOSED_CLASS)) or (lw in RISC_CHANNEL_WORDS)
        for lw in vocab
    }

    c_len = max(1, len(clauses))
    w_len = max(1, len(vocab))
    meta = torch.zeros((c_len, 20, 7), dtype=torch.float32)
    wids = torch.zeros((c_len, 20), dtype=torch.long)
    vm = torch.zeros((c_len, 20), dtype=torch.bool)
    zm = torch.zeros((c_len, 20), dtype=torch.bool)
    qm = torch.zeros((c_len,), dtype=torch.bool)

    for ci, (rw, iq) in enumerate(clauses):
        qm[ci] = iq
        lc = len(rw)
        is_single_msg = (not iq) and (lc == 1 and rw[0].lower() in RISC_CHANNEL_WORDS)
        has_other_ent = (not iq) and any(
            is_entity_like[w.lower()] and (w.lower() not in q_subj) for w in rw
        )
        for ti, w in enumerate(rw):
            lw = w.lower()
            wids[ci, ti] = vocab[lw]
            vm[ci, ti] = True
            zm[ci, ti] = on_z[lw]
            meta[ci, ti] = torch.tensor(
                [
                    float(ti == lc - 1),
                    float(on_z[lw]),
                    float(is_entity_like[lw]),
                    float(lw in q_subj),
                    float(has_other_ent),
                    float(is_single_msg),
                    float(iq),
                ],
                dtype=torch.float32,
            )

    if not qm.any():
        qm[-1] = True
    msg_wids = [vocab.get(mw, -1) for mw in RISC_CHANNEL_WORDS]
    return meta, wids, vm, zm, qm, w_len, msg_wids


def pack_clause_graphs(docs: Sequence[DocFeatures]) -> PackedBatch:
    """Pack a batch of variable-size document clause graphs into disjoint tensor blocks."""
    tw = sum(d[5] for d in docs)
    wc = 0
    ws: List[torch.Tensor] = []
    qd: List[int] = []
    mw_mat: List[List[int]] = []
    for di, d in enumerate(docs):
        ws.append(d[1] + wc)
        qd.extend([di] * int(d[4].sum().item()))
        mw_mat.append([(wid + wc) if wid >= 0 else -1 for wid in d[6]])
        wc += d[5]
    return (
        torch.cat([d[0] for d in docs], dim=0),
        torch.cat(ws, dim=0),
        torch.cat([d[2] for d in docs], dim=0),
        torch.cat([d[3] for d in docs], dim=0),
        torch.cat([d[4] for d in docs], dim=0),
        tw,
        len(docs),
        torch.tensor(qd, dtype=torch.long),
        torch.tensor(mw_mat, dtype=torch.long),
    )


class EmergentRelationalAgent(nn.Module):
    """Weight-sharing Speaker + Listener + Solo deductive policy over open-vocab clause graphs.

    When `grounded=True` (default), enforces Closed-World Conjunctive Groundedness (Product T-Norm
    over intra-clause antecedent predicates + Noisy-OR across clauses deriving the same predicate).
    When `grounded=False` (`G-Ungrounded` ablation), removes the closed-world causal support gate.
    """

    def __init__(self, hidden: int = 32, grounded: bool = True) -> None:
        super().__init__()
        self.grounded = grounded
        self.mlp = nn.Sequential(
            nn.Linear(18, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.w_scale = nn.Parameter(torch.tensor(0.0))
        self.w_bias = nn.Parameter(torch.tensor(0.0))
        self.sp_head = nn.Linear(2, 1, bias=False)
        nn.init.normal_(self.sp_head.weight, mean=0.5, std=0.1)
        self.sp_word_bias = nn.Parameter(torch.zeros(len(RISC_CHANNEL_WORDS)))

    def propagate(self, col: PackedBatch, ticks: int = 6) -> torch.Tensor:
        meta, wids, vm, zm, qm, tw, _, _, _ = col
        zf = zm.float().unsqueeze(-1)
        mf = vm.float().unsqueeze(-1)
        mm = meta * mf
        meta_pref = torch.cumsum(mm, dim=1) - mm
        zcnt_pref = torch.cumsum(zf, dim=1) - zf
        zcnt_after = zf.sum(dim=1, keepdim=True) - zcnt_pref - zf

        nqz = zm & (~qm.unsqueeze(1))
        aw = wids[nqz]
        in_qp_pref = meta_pref[:, :, 3:4][nqz]
        has_other_ent = meta[:, :, 4:5][nqz]
        is_msg_tok = meta[:, :, 5:6][nqz]
        same_or_univ = (1.0 - has_other_ent).clamp(min=0.0)
        is_atomic_nqz = (zcnt_pref[nqz] < 0.5).float()
        atomic_anchor = torch.tanh(2.0 * (in_qp_pref + is_msg_tok).clamp(min=0.0))

        z = torch.zeros((tw, 1), dtype=torch.float32)
        for _ in range(ticks):
            zt = z[wids] * zf
            zp_sum = torch.cumsum(zt, dim=1) - zt
            log_z_slot = torch.log(z[wids].clamp(min=1e-6)) * zf
            log_pref = torch.cumsum(log_z_slot, dim=1) - log_z_slot
            conj_pref = torch.exp(log_pref)

            inp = torch.cat([meta, meta_pref, conj_pref, zp_sum, zcnt_pref, zcnt_after], dim=-1)[nqz]
            raw_p = torch.sigmoid(self.mlp(inp))
            if self.grounded:
                causal_sup = same_or_univ * (
                    is_atomic_nqz * atomic_anchor + (1.0 - is_atomic_nqz) * conj_pref[nqz]
                )
                eff_p = (raw_p * causal_sup).clamp(max=1.0 - 1e-6)
            else:
                eff_p = raw_p.clamp(max=1.0 - 1e-6)

            acc = torch.zeros((tw, 1), dtype=torch.float32)
            acc.index_add_(0, aw, torch.log(1.0 - eff_p))
            z = 1.0 - torch.exp(acc)
        return z

    def answer_logits(self, col: PackedBatch, ticks: int = 6) -> torch.Tensor:
        _, wids, vm, zm, qm, _, nd, qd, _ = col
        z = self.propagate(col, ticks=ticks)
        qz = z[wids[qm]]
        qzm = (vm[qm] & zm[qm]).float().unsqueeze(-1)
        qp = (qz * qzm).sum(dim=1) / qzm.sum(dim=1).clamp(min=1.0)
        dq = torch.zeros((nd, 1), dtype=torch.float32)
        dq.index_add_(0, qd, qp)
        yl = F.softplus(self.w_scale) * (dq.squeeze(-1) - 0.5) + self.w_bias
        return torch.stack([yl, -yl], dim=-1)

    def speaker_logits(self, col: PackedBatch, ticks: int = 6) -> torch.Tensor:
        _, wids, vm, zm, qm, tw, _, _, mw_mat = col
        z = self.propagate(col, ticks=ticks)
        zf = zm.float()
        zt = z[wids, 0] * zf
        clause_z_tot = zt.sum(dim=1)
        nq_mask = (~qm).unsqueeze(1) & vm
        co_per_pos = (clause_z_tot.unsqueeze(1) - zt).clamp(min=0.0) * nq_mask.float()
        word_co_z = torch.zeros((tw,), dtype=torch.float32)
        word_co_z.index_add_(0, wids[nq_mask], co_per_pos[nq_mask])

        present = (mw_mat >= 0).float()
        safe_ids = mw_mat.clamp(min=0)
        co_mw = word_co_z[safe_ids] * present
        feats = torch.stack([present, co_mw], dim=-1)
        return self.sp_head(feats).squeeze(-1) + self.sp_word_bias.unsqueeze(0)


def build_seed_training_problems(seed: int, episodes_per_depth: int = 80) -> List[SplitProblem]:
    """Generate deterministic balanced training problems strictly below `TRAIN_SEED_CEILING`."""
    base = seed * 100_000 + 5_000
    total = episodes_per_depth * 3
    if base + total >= TRAIN_SEED_CEILING:
        raise ValueError(f"Seed {seed} exceeds TRAIN_SEED_CEILING ({TRAIN_SEED_CEILING}).")
    choices = ((1, 1), (1, 2), (2, 2), (2, 1))
    probs: List[SplitProblem] = []
    for i in range(total):
        depth = 1 if i < episodes_per_depth else (2 if i < 2 * episodes_per_depth else 3)
        probs.append(
            generate_problem(
                seed=base + i,
                depth=depth,
                template_family="train",
                token_counter=approximate_bpe_token_count,
                force_chain_choices=choices[i % 4],
            )
        )
    return probs


def train_deduction_arm(
    arm: SweepArm,
    seed: int,
    episodes_per_depth: int = 80,
    steps: int = 260,
    lr: float = 1.5e-2,
    kl_coef: float = 0.02,
) -> EmergentRelationalAgent:
    """Train one `(arm, seed)` checkpoint under identical problem budgets."""
    torch.manual_seed(seed)
    grounded = arm != "G-Ungrounded"
    agent = EmergentRelationalAgent(hidden=32, grounded=grounded)
    if arm == "P":
        agent.eval()
        return agent

    probs = build_seed_training_problems(seed=seed, episodes_per_depth=episodes_per_depth)
    targets = torch.tensor([0 if p.label == "yes" else 1 for p in probs], dtype=torch.long)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)

    if arm == "S":
        # Full-information solo supervised ceiling control (no two-player bottleneck).
        solo_feats = [extract_open_vocab_clause_graph(f"{p.all_premises_text}\n{p.query_text}") for p in probs]
        col_d1, g_d1 = pack_clause_graphs(solo_feats[:episodes_per_depth]), targets[:episodes_per_depth]
        col_all = pack_clause_graphs(solo_feats)
        stage1_steps = int(steps * 0.46)
        for st in range(steps):
            c_cur, g_cur, tk = (col_d1, g_d1, 4) if st < stage1_steps else (col_all, targets, 6)
            loss = F.cross_entropy(agent.answer_logits(c_cur, ticks=tk), g_cur)
            opt.zero_grad()
            loss.backward()
            opt.step()
        agent.eval()
        return agent

    eps = [wrap_split_logic_episode(p) for p in probs]

    if arm == "N":
        # Single-agent split-premise RL (no partner communication: A1 knockout control).
        li_blank_feats = [extract_open_vocab_clause_graph(e.listener_text) for e in eps]
        col_d1, g_d1 = pack_clause_graphs(li_blank_feats[:episodes_per_depth]), targets[:episodes_per_depth]
        col_all = pack_clause_graphs(li_blank_feats)
        stage1_steps = int(steps * 0.46)
        for st in range(steps):
            c_cur, g_cur, tk = (col_d1, g_d1, 4) if st < stage1_steps else (col_all, targets, 6)
            loss = F.cross_entropy(agent.answer_logits(c_cur, ticks=tk), g_cur)
            opt.zero_grad()
            loss.backward()
            opt.step()
        agent.eval()
        return agent

    # Two-player signaling arms: `G-Ungrounded`, `G-Cold`, `G-free`, `G-KL`
    sp_feats = [extract_open_vocab_clause_graph(e.speaker_text) for e in eps]
    li_feats_by_m = [
        [extract_open_vocab_clause_graph(f"{e.listener_text}\n{w}.") for e in eps]
        for w in RISC_CHANNEL_WORDS
    ]
    m_count = len(RISC_CHANNEL_WORDS)
    col_sp_d1 = pack_clause_graphs(sp_feats[:episodes_per_depth])
    col_li_d1_cat = pack_clause_graphs(
        [doc for m in range(m_count) for doc in li_feats_by_m[m][:episodes_per_depth]]
    )
    g_d1 = targets[:episodes_per_depth]

    col_sp_all = pack_clause_graphs(sp_feats)
    col_li_all_cat = pack_clause_graphs(
        [doc for m in range(m_count) for doc in li_feats_by_m[m]]
    )

    eff_kl = 0.0 if arm == "G-free" else kl_coef
    stage1_steps = int(steps * 0.46)
    mc_gen = torch.Generator().manual_seed(10_000 + seed)

    for st in range(steps):
        if arm == "G-Cold":
            # Cold-start 1-sample Monte-Carlo REINFORCE directly on mixed depths 1..3 (no curriculum, no Rao-Blackwellization)
            sp_l = agent.speaker_logits(col_sp_all, ticks=6)
            sp_p = F.softmax(sp_l, dim=-1)
            log_sp = F.log_softmax(sp_l, dim=-1)
            kl_unif = (sp_p * (log_sp + math.log(float(m_count)))).sum(dim=-1).mean()

            sampled_m = torch.multinomial(sp_p.detach(), num_samples=1, generator=mc_gen).squeeze(-1)
            # Build sampled listener batch for the single sampled message per episode
            sampled_li_docs = [li_feats_by_m[int(sampled_m[i].item())][i] for i in range(len(eps))]
            ans_l = agent.answer_logits(pack_clause_graphs(sampled_li_docs), ticks=6)
            ans_p = F.softmax(ans_l, dim=-1)
            log_ans = F.log_softmax(ans_l, dim=-1)
            sampled_a = torch.multinomial(ans_p.detach(), num_samples=1, generator=mc_gen).squeeze(-1)

            reward = (sampled_a == targets).float()  # raw unbaselined binary payoff in {0, 1}
            idx = torch.arange(len(eps))
            pg_loss = -(reward * (log_sp[idx, sampled_m] + log_ans[idx, sampled_a])).mean()
            loss = pg_loss + eff_kl * kl_unif
        else:
            # Variance-reduced (Rao-Blackwellized) cooperative objective + depth 1 -> 2 -> 3 curriculum
            c_sp, c_li_cat, gc, tk = (
                (col_sp_d1, col_li_d1_cat, g_d1, 4) if st < stage1_steps else (col_sp_all, col_li_all_cat, targets, 6)
            )
            sp_l = agent.speaker_logits(c_sp, ticks=tk)
            sp_p = F.softmax(sp_l, dim=-1)
            log_sp = F.log_softmax(sp_l, dim=-1)
            kl_unif = (sp_p * (log_sp + math.log(float(m_count)))).sum(dim=-1).mean()

            n_ep = len(gc)
            idx = torch.arange(n_ep)
            all_ans_p = F.softmax(agent.answer_logits(c_li_cat, ticks=tk), dim=-1).view(m_count, n_ep, 2)
            win_mat = all_ans_p[:, idx, gc].transpose(0, 1)  # [n_ep, m_count]
            exp_win = (sp_p * win_mat).sum(dim=1)
            loss = -torch.log(exp_win.clamp(min=1e-6)).mean() + eff_kl * kl_unif

        opt.zero_grad()
        loss.backward()
        opt.step()

    agent.eval()
    return agent


def _compute_mi_and_entropy_bits(
    msg_ids: Sequence[int],
    hidden_ids: Sequence[int],
    m_count: int = len(RISC_CHANNEL_WORDS),
) -> Tuple[float, float]:
    """Compute discrete mutual information `I(M; C_1)` and marginal message entropy `H(M)` in bits."""
    joint = np.zeros((m_count, 2), dtype=np.float64)
    for m, h in zip(msg_ids, hidden_ids):
        joint[int(m), int(h)] += 1.0
    tot = float(joint.sum())
    if tot <= 0:
        return 0.0, 0.0
    joint /= tot
    pm = joint.sum(axis=1, keepdims=True)
    ph = joint.sum(axis=0, keepdims=True)

    mi = 0.0
    for r in range(m_count):
        for c in range(2):
            if joint[r, c] > 0 and pm[r, 0] > 0 and ph[0, c] > 0:
                mi += float(joint[r, c] * math.log2(joint[r, c] / (pm[r, 0] * ph[0, c])))

    ent = 0.0
    for r in range(m_count):
        if pm[r, 0] > 0:
            ent -= float(pm[r, 0] * math.log2(pm[r, 0]))
    return mi, ent


@torch.no_grad()
def evaluate_arm_checkpoints_on_locked_sets(
    agents: Sequence[EmergentRelationalAgent],
    prepacked_eval: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate a 5-seed family of checkpoints across all 4 locked sets including A6 cross-seed stranger."""
    n_seeds = len(agents)
    out: Dict[str, Any] = {}

    for set_name, bundle in prepacked_eval.items():
        vg: torch.Tensor = bundle["targets"]
        col_solo: PackedBatch = bundle["col_solo"]
        depths: List[int] = bundle["depths"]

        solo_accs: List[float] = []
        solo_by_depth_seeds: Dict[str, List[float]] = {}
        for ag in agents:
            preds = ag.answer_logits(col_solo, ticks=8).argmax(dim=-1)
            hits = (preds == vg).float()
            solo_accs.append(float(hits.mean().item()))
            for d_val in sorted(set(depths)):
                d_mask = torch.tensor([d == d_val for d in depths], dtype=torch.bool)
                solo_by_depth_seeds.setdefault(str(d_val), []).append(float(hits[d_mask].mean().item()))

        solo_mean, solo_ci, solo_sd = mean_and_ci95(solo_accs)
        set_summary: Dict[str, Any] = {
            "num_items": int(len(vg)),
            "solo_transfer_acc": {
                "mean": solo_mean,
                "ci95": solo_ci,
                "std": solo_sd,
                "per_seed": solo_accs,
            },
            "solo_by_depth_mean": {
                d_k: mean_and_ci95(vals)[0] for d_k, vals in sorted(solo_by_depth_seeds.items())
            },
        }

        if bundle["has_two_player"]:
            veps: List[MenagerieEpisode] = bundle["episodes"]
            col_sp: PackedBatch = bundle["col_sp"]
            col_li_1p: PackedBatch = bundle["col_li_1p"]
            li_docs_by_m: List[List[DocFeatures]] = bundle["li_docs_by_m"]
            lob_docs_by_m: List[List[DocFeatures]] = bundle["lob_docs_by_m"]
            hidden_ids = [e.hidden_state_id for e in veps]

            live_accs: List[float] = []
            stranger_accs: List[float] = []
            shuf_accs: List[float] = []
            a1_accs: List[float] = []
            a12_accs: List[float] = []
            mis: List[float] = []
            ents: List[float] = []

            msg_by_seed = [ag.speaker_logits(col_sp, ticks=8).argmax(dim=-1).tolist() for ag in agents]

            for s_idx, ag in enumerate(agents):
                m_ids = msg_by_seed[s_idx]
                col_live = pack_clause_graphs([li_docs_by_m[m][i] for i, m in enumerate(m_ids)])
                live_accs.append(float((ag.answer_logits(col_live, ticks=8).argmax(dim=-1) == vg).float().mean().item()))

                # A6 Cross-Seed Stranger: Speaker `s_idx` paired with independently trained Listener `(s_idx + 1) % n_seeds`
                partner = agents[(s_idx + 1) % n_seeds]
                stranger_accs.append(
                    float((partner.answer_logits(col_live, ticks=8).argmax(dim=-1) == vg).float().mean().item())
                )

                # A3 Message Permutation (cyclic shift by 1 across distinct problems)
                col_shuf = pack_clause_graphs(
                    [li_docs_by_m[m_ids[(i + 1) % len(m_ids)]][i] for i in range(len(m_ids))]
                )
                shuf_accs.append(float((ag.answer_logits(col_shuf, ticks=8).argmax(dim=-1) == vg).float().mean().item()))

                # A1 Single-Agent (no message)
                a1_accs.append(float((ag.answer_logits(col_li_1p, ticks=8).argmax(dim=-1) == vg).float().mean().item()))

                # A12 Listener Lobotomy ([blank] premises + live Speaker message)
                col_lob = pack_clause_graphs([lob_docs_by_m[m][i] for i, m in enumerate(m_ids)])
                a12_accs.append(float((ag.answer_logits(col_lob, ticks=8).argmax(dim=-1) == vg).float().mean().item()))

                mi_b, ent_b = _compute_mi_and_entropy_bits(m_ids, hidden_ids)
                mis.append(mi_b)
                ents.append(ent_b)

            for key, arr in (
                ("two_player_acc", live_accs),
                ("a6_stranger_acc", stranger_accs),
                ("a3_shuffled_acc", shuf_accs),
                ("a1_single_agent_acc", a1_accs),
                ("a12_lobotomized_acc", a12_accs),
                ("mutual_info_bits", mis),
                ("message_entropy_bits", ents),
            ):
                m_v, ci_v, sd_v = mean_and_ci95(arr)
                set_summary[key] = {"mean": m_v, "ci95": ci_v, "std": sd_v, "per_seed": arr}

        out[set_name] = set_summary
    return out


def _prepack_locked_eval_sets(eval_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load, hash-verify, and pre-featurize all four locked SHA-256 evaluation sets once."""
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    bundles: Dict[str, Dict[str, Any]] = {}

    for set_name in ("in_distribution", "deeper", "reworded", "external"):
        fpath = eval_dir / f"{set_name}.jsonl"
        actual_sha = sha256_file(fpath)
        if actual_sha != manifest["sets"][set_name]["sha256"]:
            raise AssertionError(f"SHA-256 lock violation on {fpath}")
        items = load_eval_set(fpath)
        targets = torch.tensor([0 if it.label == "yes" else 1 for it in items], dtype=torch.long)
        col_solo = pack_clause_graphs(
            [extract_open_vocab_clause_graph(f"{it.all_premises_text}\n{it.query_text}") for it in items]
        )
        b: Dict[str, Any] = {
            "items": items,
            "targets": targets,
            "depths": [it.depth for it in items],
            "col_solo": col_solo,
            "has_two_player": items[0].split_problem is not None,
        }
        if b["has_two_player"]:
            veps = [wrap_split_logic_episode(it.split_problem) for it in items if it.split_problem is not None]
            b["episodes"] = veps
            b["col_sp"] = pack_clause_graphs([extract_open_vocab_clause_graph(e.speaker_text) for e in veps])
            b["col_li_1p"] = pack_clause_graphs([extract_open_vocab_clause_graph(e.listener_text) for e in veps])
            b["li_docs_by_m"] = [
                [extract_open_vocab_clause_graph(f"{e.listener_text}\n{w}.") for e in veps]
                for w in RISC_CHANNEL_WORDS
            ]
            b["lob_docs_by_m"] = [
                [extract_open_vocab_clause_graph(f"{e.lobotomized_listener_text}\n{w}.") for e in veps]
                for w in RISC_CHANNEL_WORDS
            ]
        bundles[set_name] = b
    return bundles


@torch.no_grad()
def evaluate_pretrained_gpt2_reference(
    eval_dir: Path,
    device_str: str = "auto",
    model_id: str = "openai-community/gpt2",
) -> Optional[Dict[str, Any]]:
    """Evaluate offline-cached `openai-community/gpt2` (`124M`) zero-shot reference on locked sets."""
    from emergent_inference.evaluation import evaluate_game_drift_and_shuffle
    from emergent_inference.model import (
        load_pretrained_lm,
        load_tokenizer,
        predict_constrained_yes_no_batch,
        release_accelerator_memory,
        resolve_answer_token_ids,
        resolve_device,
    )
    from emergent_inference.prompts import format_solo_direct_prompt

    try:
        device = resolve_device(device_str)
        tokenizer = load_tokenizer(model_id)
        answer_ids = resolve_answer_token_ids(tokenizer)
        lm = load_pretrained_lm(model_id, device=device)
        lm.eval()
    except Exception:
        return None

    t0 = time.time()
    solo_direct: Dict[str, float] = {}
    for set_name in ("in_distribution", "deeper", "reworded", "external"):
        items = load_eval_set(eval_dir / f"{set_name}.jsonl")
        correct = 0
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            prompts = [format_solo_direct_prompt(it.all_premises_text, it.query_text) for it in batch]
            preds, _ = predict_constrained_yes_no_batch(
                lm=lm, tokenizer=tokenizer, answer_prompts=prompts, answer_ids=answer_ids
            )
            correct += sum(int(pr == it.label) for pr, it in zip(preds, batch))
        solo_direct[set_name] = correct / len(items)

    # Evaluate 2-round two-player in-game & shuffled rollout on 60 in_distribution problems
    id_items = load_eval_set(eval_dir / "in_distribution.jsonl")[:60]
    id_probs = [it.split_problem for it in id_items if it.split_problem is not None]
    gd = evaluate_game_drift_and_shuffle(
        lm=lm,
        ref_lm=lm,
        tokenizer=tokenizer,
        answer_ids=answer_ids,
        problems=id_probs,
        batch_size=30,
    )
    del lm
    release_accelerator_memory()

    return {
        "model_id": model_id,
        "device": str(device),
        "wall_time_sec": round(time.time() - t0, 3),
        "solo_direct_acc": solo_direct,
        "in_distribution_2p_in_game_acc_n60": gd.in_game_accuracy,
        "in_distribution_2p_shuffled_acc_n60": gd.shuffled_in_game_accuracy,
    }


def run_full_deduction_sweep(
    repo_root: Path,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    episodes_per_depth: int = 80,
    steps: int = 260,
    include_gpt2_reference: bool = True,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the complete Dual-Oracle Audit + 5-seed 7-arm RL & OOD transfer sweep."""
    t0 = time.time()
    eval_dir = repo_root / "data" / "eval"

    oracle_audit = run_full_dual_oracle_and_shortcut_audit(eval_dir=eval_dir)
    prepacked = _prepack_locked_eval_sets(eval_dir=eval_dir)

    arms_report: Dict[str, Any] = {}
    for arm in ALL_SWEEP_ARMS:
        arm_t0 = time.time()
        ckpts = [
            train_deduction_arm(
                arm=arm,
                seed=s,
                episodes_per_depth=episodes_per_depth,
                steps=steps,
            )
            for s in seeds
        ]
        metrics = evaluate_arm_checkpoints_on_locked_sets(ckpts, prepacked_eval=prepacked)
        arms_report[arm] = {
            "wall_time_sec": round(time.time() - arm_t0, 3),
            "seeds": list(seeds),
            "episodes_per_seed": episodes_per_depth * 3,
            "steps": 0 if arm == "P" else steps,
            "sets": metrics,
        }

    gpt2_ref = (
        evaluate_pretrained_gpt2_reference(eval_dir=eval_dir) if include_gpt2_reference else None
    )

    manifest_data = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    summary: Dict[str, Any] = {
        "study": "Thoughtscape Emergent-Inference Dual-Oracle Audit & 5-Seed Signaling Deduction Sweep",
        "git_commit": current_git_commit(repo_root),
        "seeds": list(seeds),
        "episodes_per_seed": episodes_per_depth * 3,
        "train_depths": [1, 2, 3],
        "steps_per_seed": steps,
        "deeper_lookback_reference": manifest_data.get("deeper_lookback_reference", {}),
        "dual_oracle_and_shortcut_audit": oracle_audit,
        "arms": arms_report,
        "pretrained_gpt2_reference": gpt2_ref,
        "total_wall_time_sec": round(time.time() - t0, 3),
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return summary
