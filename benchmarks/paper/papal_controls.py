"""Model-matched and 13-cell historical-stress papal control generators and scorers.

Provides two complementary synthetic control layers frozen in Rounds 1-5:
1. Tiny model-matched controls sampled directly from the exact Wall 2 stochastic kernel
   ``K_e = s b(e) I + N theta_null(e) + G (I + S) R_e`` to verify unbiased parameter recovery.
2. 13-cell historical-stress papal suite plus one Group A-style control cell:
   10 decimal digits ``0..9``, 20 Italian letters (1-4 homophones by frequency, 40 pair codes),
   24 frequent 2- and 3-letter syllables (longest-match use prob 0.7), 200 four-digit code groups
   (0% or 7% of word tokens), word-boundary marks (``p_e in {0, 0.3, 0.6, 0.9}``, 1 digit,
   2 digits, or 1 digit + 10 pair marks), optional double marks (0.2), random nulls (0.15),
   uniform i.i.d. vs round-robin homophones, and 1/200 scribal dropped/repeated digit errors.
3. Exact Round 4 Item 9 scoring separating whole-identifiable-key recovery from individual
   mapping accuracy, using atomic-glyph held-out bits-per-glyph ``B = -log_2 P(x_val)/G_val``
   and exact atomic-floor / 19-shuffle one-sided permutation criteria.

File map:
- Model-matched generator: ``ModelMatchedControl``, ``generate_model_matched_control``.
- Papal stress suite specs: ``PapalCellSpec``, ``PAPAL_STRESS_SUITE``, ``GROUP_A_STYLE_CELL``.
- Papal cipher generator: ``PapalPlantedCipher``, ``generate_papal_stress_cipher``.
- Control scoring & shuffle checks: ``PapalControlGrade``, ``ShuffleBpgCheck``,
  ``score_papal_control_fit``, ``evaluate_shuffle_control_bpg``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
from attrs import define
from numpy.typing import NDArray

from cipher_methods.fast_gpu.char_trie import (
    SPACE_SYMBOL,
    AtomicEscapeModel,
    CompiledReadingOperator,
    EscapeMode,
    apply_ortho_fold,
    build_atomic_escape_model,
)
from cipher_methods.fast_gpu.wall2_model import (
    Wall2Params,
    build_wall2_runs,
    wall2_e_step,
)

type MarkCodesMode = Literal["single", "two_digits", "one_digit_ten_pairs"]
type HomophoneChoiceMode = Literal["iid", "round_robin"]

_F64 = np.float64


# === Model-matched exact generative control ===


@define(frozen=True, slots=True)
class ModelMatchedControl:
    """Exact synthetic sample drawn directly from the Wall 2 stochastic kernel."""

    passages: tuple[str, ...]
    token_streams: tuple[tuple[tuple[str, str], ...], ...]
    planted_params: Wall2Params
    codes: tuple[str, ...]


def _sample_one_lexical_unit(
    op: CompiledReadingOperator,
    params: Wall2Params,
    ctx: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Sample ``(unit_id, dst_ctx)`` from ``D (eff_w * T_u)`` with silent skip marginalized."""
    w = params.unit_weights
    eff_w = w.copy()
    if op.space_unit >= 0:
        eff_w[op.space_unit] = float(params.p_mark)
    m_mass = (
        float(w[op.is_multi_unit] @ op.a_unit[op.is_multi_unit, ctx])
        if op.is_multi_unit.any()
        else 0.0
    )
    z_h = 1.0 + m_mass
    # Check silent boundary first (probability (1 - p_mark) * T_space[ctx, :].sum() / Z_h)
    cur_ctx = ctx
    if op.space_unit >= 0 and params.p_mark < 1.0:
        sp_row = op.t_space[ctx]
        p_silent = (1.0 - float(params.p_mark)) * float(sp_row.sum()) / z_h
        if float(rng.random()) < p_silent:
            sp_probs = sp_row / float(sp_row.sum())
            cur_ctx = int(rng.choice(op.num_contexts, p=sp_probs))
            z_h = 1.0 + (
                float(w[op.is_multi_unit] @ op.a_unit[op.is_multi_unit, cur_ctx])
                if op.is_multi_unit.any()
                else 0.0
            )
    slot_weights = eff_w[op.slot_unit] * op.p0[:, cur_ctx]
    tot = float(slot_weights.sum())
    if tot <= 0.0:
        raise RuntimeError(f"Zero lexical departure mass from context {cur_ctx}")
    q_idx = int(rng.choice(op.num_slots, p=slot_weights / tot))
    return int(op.slot_unit[q_idx]), int(op.slot_dst[q_idx])


def _sample_one_model_matched_run(
    op: CompiledReadingOperator,
    params: Wall2Params,
    codes: Sequence[str],
    escape_model: AtomicEscapeModel,
    target_pieces: int,
    rng: np.random.Generator,
    escape_mode: EscapeMode,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    s_rate = float(params.rho_escape) if escape_mode == "on" else 0.0
    esc_glyphs = [*sorted(escape_model.probs.keys()), escape_model.oov_glyph]
    esc_p = np.array(
        [*(escape_model.probs[g] for g in esc_glyphs[:-1]), escape_model.oov_prob], dtype=_F64
    )
    esc_p /= float(esc_p.sum())
    ctx = 0
    chunks: list[str] = []
    trace: list[tuple[str, str]] = []
    for _ in range(target_pieces):
        u_draw = float(rng.random())
        if u_draw < s_rate:
            g = esc_glyphs[int(rng.choice(len(esc_glyphs), p=esc_p))]
            chunks.append(g)
            trace.append((g, "#"))
            continue
        is_sp = bool(op.ctx_ends_with_space[ctx])
        r_h = (
            float(params.rho_null_space if is_sp else params.rho_null_mid)
            if op.null_unit >= 0
            else 0.0
        )
        if op.null_unit >= 0 and float(rng.random()) < r_h:
            th_n = params.theta[:, op.null_unit]
            cid = int(rng.choice(len(codes), p=th_n / float(th_n.sum())))
            chunks.append(codes[cid])
            trace.append((codes[cid], ""))
            continue
        uid, nxt_ctx = _sample_one_lexical_unit(op, params, ctx, rng)
        th_u = params.theta[:, uid]
        cid = int(rng.choice(len(codes), p=th_u / float(th_u.sum())))
        chunks.append(codes[cid])
        trace.append((codes[cid], op.units[uid]))
        ctx = nxt_ctx
    return "".join(chunks), tuple(trace)


def generate_model_matched_control(
    op: CompiledReadingOperator,
    params: Wall2Params,
    codes: Sequence[str],
    escape_model: AtomicEscapeModel,
    run_piece_counts: Sequence[int],
    rng: np.random.Generator,
    *,
    escape_mode: EscapeMode = "on",
) -> ModelMatchedControl:
    """Sample exact model-matched passages directly from ``K_e`` for recovery verification.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_char_trie_lm, compile_reading_operator,
        ... )
        >>> lm = build_char_trie_lm(["aba", "bab"] * 8, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
        >>> esc = build_atomic_escape_model(["0101"])
        >>> ctl = generate_model_matched_control(
        ...     op, Wall2Params.uniform(op, 2), ["0", "1"], esc, [8, 8], np.random.default_rng(0)
        ... )
        >>> len(ctl.passages) == 2 and all(len(p) == 8 for p in ctl.passages)
        True
    """
    passages: list[str] = []
    streams: list[tuple[tuple[str, str], ...]] = []
    for n_pcs in run_piece_counts:
        text, trace = _sample_one_model_matched_run(
            op, params, codes, escape_model, int(n_pcs), rng, escape_mode
        )
        passages.append(text)
        streams.append(trace)
    return ModelMatchedControl(
        passages=tuple(passages),
        token_streams=tuple(streams),
        planted_params=params,
        codes=tuple(codes),
    )


# === 13-cell historical-stress papal control suite ===


@define(frozen=True, slots=True)
class PapalCellSpec:
    """Specification of one historical-stress papal control cell."""

    name: str
    target_digits: int = 24_000
    p_mark: float = 0.6
    mark_codes_mode: MarkCodesMode = "single"
    double_mark_rate: float = 0.0
    random_null_rate: float = 0.0
    code_group_share: float = 0.07
    homophone_mode: HomophoneChoiceMode = "iid"
    error_rate: float = 0.005
    syllable_use_prob: float = 0.7
    num_code_groups: int = 200
    num_syllables: int = 24


PAPAL_STRESS_SUITE: Final[tuple[PapalCellSpec, ...]] = (
    PapalCellSpec("base"),
    PapalCellSpec("len_6k", target_digits=6_000),
    PapalCellSpec("len_12k", target_digits=12_000),
    PapalCellSpec("len_40k", target_digits=40_000),
    PapalCellSpec("pe_0", p_mark=0.0),
    PapalCellSpec("pe_03", p_mark=0.3),
    PapalCellSpec("pe_09", p_mark=0.9),
    PapalCellSpec("marks_2digit", mark_codes_mode="two_digits"),
    PapalCellSpec("marks_1digit_10pairs", mark_codes_mode="one_digit_ten_pairs"),
    PapalCellSpec("double_marks", double_mark_rate=0.2),
    PapalCellSpec("random_nulls", random_null_rate=0.15),
    PapalCellSpec("no_groups", code_group_share=0.0),
    PapalCellSpec("round_robin", homophone_mode="round_robin"),
)
"""Exact 13 one-factor-at-a-time historical-stress papal cells."""

GROUP_A_STYLE_CELL: Final[PapalCellSpec] = PapalCellSpec(
    name="group_a_style",
    target_digits=24_000,
    p_mark=0.0,
    mark_codes_mode="single",
    double_mark_rate=0.0,
    random_null_rate=1.0 / 3.0,  # 1 null opportunity per core piece -> ~25% null piece share
    code_group_share=0.0,
    homophone_mode="iid",
    error_rate=0.0,
)
"""Group A-style unmarked null control cell paired with the 13 papal cells."""


@define(frozen=True, slots=True)
class PapalKeyTable:
    """Prefix-free 10-digit (``0..9``) papal cipher table built for one stress cell."""

    letter_codes: dict[str, tuple[str, ...]]
    syllable_codes: dict[str, str]
    word_group_codes: dict[str, str]
    mark_codes: tuple[str, ...]
    null_codes: tuple[str, ...]
    code_to_reading: dict[str, str]


@define(frozen=True, slots=True)
class PapalGoldEvent:
    """Exact provenance record for one emitted event in a papal stress cipher."""

    intended_code: str
    observed_code: str
    reading: str
    start_offset: int
    end_offset: int
    corrupted: bool
    passage_idx: int
    bisected: bool


@define(frozen=True, slots=True)
class PapalPlantedCipher:
    """Generated historical-stress papal cipher with train/val splits and gold annotations."""

    spec: PapalCellSpec
    seed: int
    key: PapalKeyTable
    train_passages: tuple[str, ...]
    val_passages: tuple[str, ...]
    gold_tokens: tuple[tuple[str, str], ...]
    observed_code_counts: dict[str, int]
    identifiable_code_map: dict[str, str]
    planted_mark_mass: float
    planted_group_share: float
    gold_events: tuple[PapalGoldEvent, ...] = ()
    realized_null_piece_share: float = 0.0
    realized_group_token_share: float = 0.0
    realized_mark_rate: float = 0.0
    realized_error_rate: float = 0.0
    bisected_split_tokens: int = 0
    realized_letter_slots: int = 0


def _homophone_allocation(
    char_freq: Counter[str], total_slots: int = 40, *, lo: int = 1, hi: int = 4
) -> dict[str, int]:
    """Deterministic Hamilton (largest-remainder) bounded apportionment in ``[lo, hi]``."""
    letters = sorted(char_freq.keys(), key=lambda ch: (-char_freq[ch], ch))
    n = len(letters)
    if n == 0:
        raise ValueError("Plaintext must contain at least one letter")
    if n * lo > total_slots:
        raise ValueError(
            f"Alphabet of {n} letters cannot fit inside {total_slots} slots with min {lo} each"
        )
    target = min(total_slots, n * hi)
    counts = {ch: lo for ch in letters}
    rem = target - n * lo
    while rem > 0:
        elig = [ch for ch in letters if counts[ch] < hi]
        if not elig:
            break
        tot_f = float(sum(char_freq[ch] for ch in elig))
        quotas = {ch: (float(rem) * float(char_freq[ch]) / tot_f) for ch in elig}
        added = 0
        for ch in elig:
            give = min(hi - counts[ch], math.floor(quotas[ch]))
            counts[ch] += give
            added += give
        rem -= added
        if rem > 0:
            rem_elig = [ch for ch in elig if counts[ch] < hi]
            rem_elig.sort(
                key=lambda ch: (-(quotas[ch] - math.floor(quotas[ch])), -char_freq[ch], ch)
            )
            for ch in rem_elig[:rem]:
                counts[ch] += 1
                rem -= 1
    return counts


def _select_frequent_syllables(words: Sequence[str], num_syllables: int) -> list[str]:
    sub_counts: Counter[str] = Counter()
    for w in words:
        for k in (2, 3):
            for i in range(0, max(0, len(w) - k + 1)):
                sub_counts[w[i : i + k]] += 1
    ranked = [s for s, _ in sub_counts.most_common(num_syllables * 4)]
    return ranked[:num_syllables]


def _mark_codes_for_mode(mode: MarkCodesMode) -> tuple[str, ...]:
    if mode == "single":
        return ("8",)
    if mode == "two_digits":
        return ("8", "9")
    return ("8", *(f"9{d}" for d in "0123456789"))


def _assign_word_group_codes(
    words: Sequence[str], num_code_groups: int, rng: np.random.Generator
) -> dict[str, str]:
    word_counts = Counter(w for w in words if len(w) >= 3)
    top_words = [w for w, _ in word_counts.most_common(num_code_groups * 2)]
    digits = "0123456789"
    group_pool = [f"0{d1}{d2}{d3}" for d1 in digits for d2 in digits for d3 in digits]
    g_perm = rng.permutation(len(group_pool))
    out: dict[str, str] = {}
    for idx, w in enumerate(top_words[:num_code_groups]):
        out[w] = group_pool[int(g_perm[idx])]
    return out


def _build_papal_key_table(
    words: Sequence[str], spec: PapalCellSpec, rng: np.random.Generator
) -> PapalKeyTable:
    """Construct a prefix-free decimal ``0..9`` papal table covering ALL folded letters."""
    char_freq = Counter(ch for w in words for ch in w)
    letters_sorted = sorted(char_freq.keys(), key=lambda ch: (-char_freq[ch], ch))
    pair_pool = [f"{a}{b}" for a in "1234567" for b in "0123456789"]
    perm = rng.permutation(len(pair_pool))
    shuffled_pairs: list[str] = [pair_pool[int(perm[i])] for i in range(len(pair_pool))]

    alloc = _homophone_allocation(char_freq, total_slots=min(40, len(letters_sorted) * 4))
    cursor = 0
    letter_codes: dict[str, tuple[str, ...]] = {}
    code_to_reading: dict[str, str] = {}
    for ch in letters_sorted:
        k = alloc[ch]
        assigned = tuple(shuffled_pairs[cursor : cursor + k])
        cursor += k
        letter_codes[ch] = assigned
        for c in assigned:
            code_to_reading[c] = ch

    syllable_codes: dict[str, str] = {}
    for syl in _select_frequent_syllables(words, spec.num_syllables):
        if cursor >= len(shuffled_pairs) - 6:
            break
        code = shuffled_pairs[cursor]
        cursor += 1
        syllable_codes[syl] = code
        code_to_reading[code] = syl

    null_codes: tuple[str, ...] = (
        tuple(shuffled_pairs[cursor : cursor + 6]) if spec.random_null_rate > 0.0 else ()
    )
    for nc in null_codes:
        code_to_reading[nc] = ""

    mark_codes = _mark_codes_for_mode(spec.mark_codes_mode)
    for mc in mark_codes:
        code_to_reading[mc] = SPACE_SYMBOL

    word_group_codes = _assign_word_group_codes(words, spec.num_code_groups, rng)
    for w, gc in word_group_codes.items():
        code_to_reading[gc] = f"<GROUP:{w}>"

    return PapalKeyTable(
        letter_codes=letter_codes,
        syllable_codes=syllable_codes,
        word_group_codes=word_group_codes,
        mark_codes=mark_codes,
        null_codes=null_codes,
        code_to_reading=code_to_reading,
    )


def _pick_homophone(
    choices: tuple[str, ...],
    key_name: str,
    mode: HomophoneChoiceMode,
    rr_state: dict[str, int],
    rng: np.random.Generator,
) -> str:
    if len(choices) == 1:
        return choices[0]
    if mode == "round_robin":
        idx = rr_state.get(key_name, 0) % len(choices)
        rr_state[key_name] = idx + 1
        return choices[idx]
    return choices[int(rng.integers(0, len(choices)))]


def _match_syllable(
    word: str, pos: int, syllable_codes: dict[str, str], use_prob: float, rng: np.random.Generator
) -> str | None:
    for k in (3, 2):
        sub = word[pos : pos + k]
        if len(sub) == k and sub in syllable_codes and float(rng.random()) < use_prob:
            return sub
    return None


def _encode_word_into_tokens(
    word: str,
    key: PapalKeyTable,
    spec: PapalCellSpec,
    rr_state: dict[str, int],
    rng: np.random.Generator,
) -> list[tuple[str, str]]:
    use_group = (
        spec.code_group_share > 0.0
        and word in key.word_group_codes
        and float(rng.random()) < min(1.0, spec.code_group_share * 4.0)
    )
    if use_group:
        return [(key.word_group_codes[word], f"<GROUP:{word}>")]
    tokens: list[tuple[str, str]] = []
    i = 0
    while i < len(word):
        matched = _match_syllable(word, i, key.syllable_codes, spec.syllable_use_prob, rng)
        if matched is not None:
            tokens.append((key.syllable_codes[matched], matched))
            i += len(matched)
            continue
        ch = word[i]
        if ch in key.letter_codes:
            c = _pick_homophone(key.letter_codes[ch], ch, spec.homophone_mode, rr_state, rng)
            tokens.append((c, ch))
        i += 1
    return tokens


def _inject_scribal_error(code: str, rng: np.random.Generator) -> str:
    if not code:
        return code
    if len(code) > 1 and float(rng.random()) < 0.5:
        pos = int(rng.integers(0, len(code)))
        return code[:pos] + code[pos + 1 :]
    pos = int(rng.integers(0, len(code)))
    return code[: pos + 1] + code[pos] + code[pos + 1 :]


def _chunk_stream(raw: str, chunk_digits: int) -> tuple[str, ...]:
    return tuple(
        chunk
        for i in range(0, len(raw), chunk_digits)
        if (chunk := raw[i : i + chunk_digits])
    )


def _annotate_gold_events(
    raw_events: Sequence[tuple[str, str, str, bool]],
    split_at: int,
    chunk_digits: int,
) -> tuple[tuple[PapalGoldEvent, ...], Counter[str], int]:
    """Attach exact character offsets, training passage index, and bisection flags."""
    events: list[PapalGoldEvent] = []
    train_uncorrupted: Counter[str] = Counter()
    bisected_cnt = 0
    cursor = 0
    for intended, observed, reading, corrupted in raw_events:
        start = cursor
        end = cursor + len(observed)
        cursor = end
        in_train = end <= split_at
        if in_train:
            p_start = start // chunk_digits
            p_end = max(start, end - 1) // chunk_digits
            bisected = p_start != p_end
            p_idx = p_start
        elif start < split_at < end:
            bisected = True
            p_idx = -1
        else:
            val_start = start - split_at
            val_end = max(val_start, end - split_at - 1)
            bisected = (val_start // chunk_digits) != (val_end // chunk_digits)
            p_idx = -1
        if bisected:
            bisected_cnt += 1
        events.append(
            PapalGoldEvent(
                intended_code=intended,
                observed_code=observed,
                reading=reading,
                start_offset=start,
                end_offset=end,
                corrupted=corrupted,
                passage_idx=p_idx,
                bisected=bisected,
            )
        )
        if in_train and not bisected and not corrupted and observed == intended:
            train_uncorrupted[intended] += 1
    return tuple(events), train_uncorrupted, bisected_cnt


def generate_papal_stress_cipher(
    plaintext_words: Sequence[str],
    spec: PapalCellSpec,
    *,
    seed: int = 0,
    val_fraction: float = 0.2,
    chunk_digits: int = 400,
) -> PapalPlantedCipher:
    """Generate one historical-stress papal cipher cell from folded plaintext words.

    Examples:
        >>> words = ["che", "per", "con", "non", "del", "della", "roma", "papa"] * 120
        >>> spec = PapalCellSpec("mini", target_digits=500)
        >>> c = generate_papal_stress_cipher(words, spec, seed=1)
        >>> sum(len(p) for p in c.train_passages) + sum(len(p) for p in c.val_passages) >= 500
        True
    """
    folded = [
        "".join(ch for ch in apply_ortho_fold(w.lower(), "latin_uv_ij") if ch.isalpha())
        for w in plaintext_words
    ]
    clean_words = [w for w in folded if w]
    if len(clean_words) < 20:
        raise ValueError("plaintext_words must supply at least 20 alphabetic words")
    rng = np.random.default_rng(seed)
    key = _build_papal_key_table(clean_words, spec, rng)
    rr_state: dict[str, int] = {}
    raw_events: list[tuple[str, str, str, bool]] = []
    digits_emitted = 0
    w_idx = 0
    n_words = len(clean_words)
    words_emitted = 0
    words_marked = 0
    words_grouped = 0

    while digits_emitted < spec.target_digits:
        word = clean_words[w_idx % n_words]
        w_idx += 1
        words_emitted += 1
        word_toks = _encode_word_into_tokens(word, key, spec, rr_state, rng)
        if len(word_toks) == 1 and word_toks[0][1].startswith("<GROUP:"):
            words_grouped += 1
        for code, reading in word_toks:
            if key.null_codes and float(rng.random()) < spec.random_null_rate:
                nc = key.null_codes[int(rng.integers(0, len(key.null_codes)))]
                raw_events.append((nc, nc, "", False))
                digits_emitted += len(nc)
            corrupt = spec.error_rate > 0.0 and float(rng.random()) < spec.error_rate
            emitted_code = _inject_scribal_error(code, rng) if corrupt else code
            raw_events.append((code, emitted_code, reading, corrupt))
            digits_emitted += len(emitted_code)
        if spec.p_mark > 0.0 and float(rng.random()) < spec.p_mark:
            words_marked += 1
            mc = key.mark_codes[int(rng.integers(0, len(key.mark_codes)))]
            raw_events.append((mc, mc, SPACE_SYMBOL, False))
            digits_emitted += len(mc)
            if spec.double_mark_rate > 0.0 and float(rng.random()) < spec.double_mark_rate:
                mc2 = key.mark_codes[int(rng.integers(0, len(key.mark_codes)))]
                raw_events.append((mc2, mc2, SPACE_SYMBOL, False))
                digits_emitted += len(mc2)

    raw_stream = "".join(obs for _, obs, _, _ in raw_events)
    split_at = max(1, round(len(raw_stream) * (1.0 - val_fraction)))
    train_passages = _chunk_stream(raw_stream[:split_at], chunk_digits)
    val_passages = _chunk_stream(raw_stream[split_at:], chunk_digits)
    gold_events, obs_counts, bisected_cnt = _annotate_gold_events(
        raw_events, split_at, chunk_digits
    )
    identifiable = {
        c: rd
        for c, rd in key.code_to_reading.items()
        if obs_counts.get(c, 0) > 0 and not rd.startswith("<GROUP:")
    }
    n_tok = max(1, len(raw_events))
    mark_mass = sum(1 for _, _, rd, _ in raw_events if rd == SPACE_SYMBOL) / float(n_tok)
    grp_share = sum(1 for _, _, rd, _ in raw_events if rd.startswith("<GROUP:")) / float(n_tok)
    null_share = sum(1 for _, _, rd, _ in raw_events if rd == "") / float(n_tok)
    err_rate = sum(1 for _, _, _, cor in raw_events if cor) / float(n_tok)
    return PapalPlantedCipher(
        spec=spec,
        seed=seed,
        key=key,
        train_passages=train_passages,
        val_passages=val_passages,
        gold_tokens=tuple((obs, rd) for _, obs, rd, _ in raw_events),
        observed_code_counts=dict(obs_counts),
        identifiable_code_map=identifiable,
        planted_mark_mass=mark_mass,
        planted_group_share=grp_share,
        gold_events=gold_events,
        realized_null_piece_share=null_share,
        realized_group_token_share=float(words_grouped) / float(max(1, words_emitted)),
        realized_mark_rate=float(words_marked) / float(max(1, words_emitted)),
        realized_error_rate=err_rate,
        bisected_split_tokens=bisected_cnt,
        realized_letter_slots=sum(len(v) for v in key.letter_codes.values()),
    )


# === Round 4 Item 9 scoring & shuffle checks ===


@define(frozen=True, slots=True)
class PapalControlGrade:
    """Comprehensive Round 4 Item 9 + Round 5 honest evaluation of one fitted control key."""

    val_signed_t_bpg: float
    val_bits_per_glyph: float
    val_atomic_floor_bpg: float
    beats_atomic_floor: bool
    val_glyphs: int
    individual_mapping_accuracy: float
    whole_identifiable_key_exact: bool
    identifiable_mappings_checked: int
    planted_p_mark: float
    fitted_p_mark: float
    planted_mark_codes: tuple[str, ...]
    found_mark_codes: tuple[str, ...]
    mark_code_recall: float
    planted_syllables_active: int
    planted_syllables_total: int
    active_multi_units: int
    share_4digit_codes: float
    representable_identifiable_mappings: int = 0
    mark_false_positives: int = 0
    syllable_weight_gt_1e_minus_4: int = 0
    syllable_code_recovered: int = 0
    share_4digit_of_lexical_null: float = 0.0
    share_4digit_of_all_pieces: float = 0.0


@define(frozen=True, slots=True)
class ShuffleBpgCheck:
    """Exact Round 4 Item 9 one-sided shuffle check on positive bits-per-glyph ``B = -T``."""

    original_bpg: float
    shuffle_bpgs: tuple[float, ...]
    count_le_original: int
    one_sided_p: float
    intact_strictly_smallest: bool
    all_scorable: bool
    expected_shuffles: int = 19


def _predicted_code_readings(
    op: CompiledReadingOperator,
    codes: Sequence[str],
    counts: NDArray[np.float64],
) -> dict[str, str]:
    """Map each code with positive support to its MAP reading (abstains on zero support)."""
    out: dict[str, str] = {}
    for cid, code in enumerate(codes):
        if float(counts[cid].sum()) > 0.0:
            out[code] = op.units[int(np.argmax(counts[cid]))]
    return out


def _eval_val_summary(
    cipher: PapalPlantedCipher,
    op: CompiledReadingOperator,
    code_to_id: dict[str, int],
    params: Wall2Params,
    esc: AtomicEscapeModel,
    escape_mode: EscapeMode,
    max_code_length: int,
    val_summary: tuple[float, NDArray[np.float64], float] | None,
) -> tuple[int, float, NDArray[np.float64], float]:
    val_glyphs = sum(len(p) for p in cipher.val_passages)
    if val_summary is not None:
        lz_val, val_counts, all_pcs_tot = val_summary
        return val_glyphs, lz_val, val_counts, all_pcs_tot
    val_runs, val_occ, _ = build_wall2_runs(cipher.val_passages, code_to_id, max_code_length, esc)
    ev = wall2_e_step(op, val_runs, val_occ, params, escape_mode=escape_mode)
    return sum(r.length for r in val_runs), float(ev.log_z.sum()), ev.counts, float(ev.total_pieces)


def score_papal_control_fit(
    cipher: PapalPlantedCipher,
    op: CompiledReadingOperator,
    codes: Sequence[str],
    params: Wall2Params,
    *,
    escape_model: AtomicEscapeModel | None = None,
    escape_mode: EscapeMode = "on",
    max_code_length: int = 4,
    train_counts: NDArray[np.float64] | None = None,
    val_summary: tuple[float, NDArray[np.float64], float] | None = None,
) -> PapalControlGrade:
    """Score a fitted Wall 2 parameter set on held-out atomic glyphs and full identifiable keys."""
    esc = (
        build_atomic_escape_model(cipher.train_passages) if escape_model is None else escape_model
    )
    code_to_id = {c: i for i, c in enumerate(codes)}
    val_glyphs, lz_val, val_counts, all_pcs_tot = _eval_val_summary(
        cipher, op, code_to_id, params, esc, escape_mode, max_code_length, val_summary
    )
    log_floor = esc.log_floor(cipher.val_passages)
    denom = float(max(1, val_glyphs)) * math.log(2.0)
    signed_t = lz_val / denom
    bpg = -signed_t
    floor_bpg = -log_floor / denom

    if train_counts is None:
        tr_runs, tr_occ, _ = build_wall2_runs(
            cipher.train_passages, code_to_id, max_code_length, esc
        )
        count_mat = wall2_e_step(op, tr_runs, tr_occ, params, escape_mode=escape_mode).counts
    else:
        count_mat = train_counts
    pred_map = _predicted_code_readings(op, codes, count_mat)
    # Freeze denominator over ALL identifiable mappings (missing codes count strictly as misses).
    total_ident = len(cipher.identifiable_code_map)
    representable = sum(1 for c in cipher.identifiable_code_map if c in code_to_id)
    correct = sum(
        1 for c, truth in cipher.identifiable_code_map.items() if pred_map.get(c) == truth
    )
    acc = float(correct) / float(total_ident) if total_ident > 0 else 0.0
    exact_whole = total_ident > 0 and correct == total_ident

    found_marks = tuple(sorted(c for c, rd in pred_map.items() if rd == SPACE_SYMBOL))
    obs_marks = tuple(
        sorted(c for c, rd in cipher.identifiable_code_map.items() if rd == SPACE_SYMBOL)
    )
    mark_hits = sum(1 for c in obs_marks if c in found_marks)
    mark_recall = float(mark_hits) / float(len(obs_marks)) if obs_marks else 1.0
    obs_mark_set = set(obs_marks)
    mark_fp = sum(1 for c in found_marks if c not in obs_mark_set)

    u_to_id = {u: i for i, u in enumerate(op.units[: op.num_lexical_units])}
    planted_syls = list(cipher.key.syllable_codes.keys())
    syl_wt_gt = sum(
        1
        for s in planted_syls
        if s in u_to_id and float(params.unit_weights[u_to_id[s]]) > 1e-4
    )
    syl_code_rec = sum(
        1
        for s, scode in cipher.key.syllable_codes.items()
        if scode in cipher.identifiable_code_map and pred_map.get(scode) == s
    )
    active_multi = int(np.count_nonzero(params.unit_weights[op.is_multi_unit] > 1e-4))
    lex_null_tot = float(val_counts.sum())
    c4_count = sum(
        float(val_counts[cid].sum()) for cid, code in enumerate(codes) if len(code) == 4
    )
    share_4d_ln = c4_count / lex_null_tot if lex_null_tot > 0.0 else 0.0
    share_4d_all = c4_count / all_pcs_tot if all_pcs_tot > 0.0 else 0.0
    return PapalControlGrade(
        val_signed_t_bpg=signed_t,
        val_bits_per_glyph=bpg,
        val_atomic_floor_bpg=floor_bpg,
        beats_atomic_floor=(math.isfinite(bpg) and bpg < floor_bpg),
        val_glyphs=val_glyphs,
        individual_mapping_accuracy=acc,
        whole_identifiable_key_exact=exact_whole,
        identifiable_mappings_checked=total_ident,
        planted_p_mark=cipher.spec.p_mark,
        fitted_p_mark=float(params.p_mark),
        planted_mark_codes=obs_marks,
        found_mark_codes=found_marks,
        mark_code_recall=mark_recall,
        planted_syllables_active=syl_wt_gt,
        planted_syllables_total=len(planted_syls),
        active_multi_units=active_multi,
        share_4digit_codes=share_4d_ln,
        representable_identifiable_mappings=representable,
        mark_false_positives=mark_fp,
        syllable_weight_gt_1e_minus_4=syl_wt_gt,
        syllable_code_recovered=syl_code_rec,
        share_4digit_of_lexical_null=share_4d_ln,
        share_4digit_of_all_pieces=share_4d_all,
    )


def evaluate_shuffle_control_bpg(
    original_bpg: float,
    shuffle_bpgs: Sequence[float],
    *,
    expected_shuffles: int = 19,
) -> ShuffleBpgCheck:
    """Apply Round 4 Item 9 exact one-sided shuffle check on positive bits-per-glyph ``B = -T``.

    Rejects empty or incomplete shuffle sets (``len(vals) != expected_shuffles``) and requires
    the intact cipher to achieve strictly smallest finite ``B`` across all ``1 + K`` fits.

    Examples:
        >>> chk = evaluate_shuffle_control_bpg(2.1, [2.5] * 19)
        >>> chk.intact_strictly_smallest, chk.one_sided_p
        (True, 0.05)
        >>> chk2 = evaluate_shuffle_control_bpg(2.5, [2.5] + [2.9] * 18)
        >>> chk2.intact_strictly_smallest, chk2.one_sided_p
        (False, 0.1)
        >>> evaluate_shuffle_control_bpg(2.1, []).intact_strictly_smallest
        False
    """
    vals = tuple(float(v) for v in shuffle_bpgs)
    complete = expected_shuffles >= 1 and len(vals) == expected_shuffles
    orig_ok = math.isfinite(original_bpg)
    all_ok = complete and orig_ok and all(math.isfinite(v) for v in vals)
    if not orig_ok or not complete:
        return ShuffleBpgCheck(
            original_bpg=original_bpg,
            shuffle_bpgs=vals,
            count_le_original=max(expected_shuffles, len(vals)),
            one_sided_p=1.0,
            intact_strictly_smallest=False,
            all_scorable=False,
            expected_shuffles=expected_shuffles,
        )
    le_cnt = sum(1 for v in vals if (not math.isfinite(v)) or v <= original_bpg)
    p_val = float(1 + le_cnt) / float(1 + len(vals))
    strictly_smallest = all_ok and all(original_bpg < v for v in vals)
    return ShuffleBpgCheck(
        original_bpg=original_bpg,
        shuffle_bpgs=vals,
        count_le_original=le_cnt,
        one_sided_p=p_val,
        intact_strictly_smallest=strictly_smallest,
        all_scorable=all_ok,
        expected_shuffles=expected_shuffles,
    )
