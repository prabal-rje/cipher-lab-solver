"""Reconstruct the ten complementary panels from the included numerical export."""

from __future__ import annotations

from statistics import fmean
from typing import Final, cast

from saved_diagnostics import diagnostic_panels
from unified_v2_lib.comparisons import number

ZOD: Final = "zodiac_408"
NUN: Final = "nunzio_1736"
PAL: Final = "pallotto_1628"
ACC: Final = "acciaiuoli_1757"
SFO: Final = "sforza_r5521_p2"
BRA: Final = "branicki_446"
Row = dict[str, object]
LABEL: Final = {
    "ceva": "Ceva",
    "morosini": "Morosini",
    NUN: "Nunzio~1736",
    ACC: "Acciaiuoli~1757",
    PAL: "Pallotto~1628",
    "francia32": "Francia~32",
    ZOD: "Zodiac-408",
    SFO: "Sforza-1492",
    BRA: "Branicki--Potocki",
    "l4": "Lampeter~4",
    "l5": "Lampeter~5",
    "copiale": "Copiale",
    "bazin": "Bazin",
    "sforza": "Sforza",
    "borg": "Borg",
}
MODES: Final = (
    (NUN, "standard", "key"),
    (PAL, "standard", "key"),
    (ZOD, "standard", "character"),
    (ZOD, "all", "character"),
    ("ceva", "regular", "regular"),
    (NUN, "regular", "regular"),
    (ACC, "regular", "regular"),
    (PAL, "regular", "regular"),
    (SFO, "standard", "positions"),
    (SFO, "standard", "types"),
    (BRA, "standard", "positions"),
    (BRA, "standard", "types"),
)
MEASURE: Final = {
    "key": "Key",
    "regular": "Key",
    "character": "Text",
    "positions": "Positions",
    "types": "Key",
}


def _item(obj: Row, *keys: str) -> Row:
    for key in keys:
        obj = cast(Row, obj[key])
    return obj


def _pct(value: object) -> str:
    return "--" if value is None else f"{100 * float(str(value)):.1f}"


def _line(cells: list[str]) -> str:
    return "    " + " & ".join(cells) + r" \\"


def _name(k: str) -> str:
    return r"\cipher{" + LABEL[k] + "}"


def _cuts(sample: Row) -> list[str]:
    return [
        _pct(_item(sample, method)[field])
        for method in ("mdl", "width2")
        for field in ("seger", "boundary_f1")
    ]


def _artificial(audit: Row, key: str) -> str:
    data = _item(audit, "unigram", "controls", key)
    cut = _item(data, "mdl")
    n = int(number(cut, "reference"))
    ceiling = int(number(cut, "exact_spans"))
    fixed = int(number(data, "fixed_hits"))
    joint = int(number(data, "joint_hits"))
    assert joint - ceiling == data["net_above_ceiling"]
    counts = [f"{v:,}" for v in (n, ceiling, fixed, joint, joint - ceiling)]
    return _line([_name(key), *_cuts(data), *counts, f"{number(data, 'net_pp'):.2f}"])


def _historical(audit: Row, key: str) -> str:
    data = _item(audit, "unigram", "archives", key, "key_parse")
    witness = _item(audit, "archives", "witness", key)
    both = _item(audit, "extension", "same_seed", key)
    joint = _item(both, "joint")
    fixed = _item(both, "fixed")
    assert joint["types"] == fixed["types"] and not joint["strict_null"]
    capacity = [
        str(joint["types"]),
        str(joint["possible"]),
        str(fixed["possible"]),
        str(_item(witness, "ctts")["representable_types"]),
    ]
    scores = [_pct(joint["strict"]), _pct(fixed["strict"])]
    return _line([_name(key), *_cuts(data), *capacity, *scores])


def _inventory(audit: Row, key: str) -> str:
    pair = _item(audit, "archives", "inventory", key, "widths")
    rows = [_item(pair, width) for width in ("1", "4")]
    scores = [
        "$" + f"{number(r, metric):,.{digits}f}".replace(",", "{,}") + "$"
        for metric, digits in (("train_objective", 1), ("val_bits_per_pos", 2))
        for r in rows
    ]
    metric = "key_accuracy" if key == "bazin" else "character_accuracy"
    label = "Key" if key == "bazin" else "Character"
    return _line([_name(key), label, *scores, *(_pct(r[metric]) for r in rows)])


def _stress(audit: Row) -> str:
    cases = (
        ("Mixed prose", "100,000", 6, "replay_ceva_s0"),
        ("Sanudo", "100,000", 6, "stress_ceva_venetian"),
        ("Mixed prose", "1,000", 6, "stress_ceva_1k_6g"),
        ("Mixed prose", "1,000", 2, "stress_ceva_1k_2g"),
    )
    lines: list[str] = []
    for name, size, order, code in cases:
        d = _item(audit, "agreement", "witness", "s2c_" + code)
        hits = f"{d['correct']}/{d['on_key']}" if d["on_key"] else "--"
        lines.append(_line([name, size, str(order), str(d["agreed_lexical"]), hits]))
    return "\n".join(lines)


def _agreement(audit: Row) -> str:
    data = _item(audit, "agreement", "fig5b")
    groups = (
        ("Overall", "overall"),
        ("One letter", "single"),
        ("Several letters", "longer"),
        ("Absent from key", "absent"),
        ("3--5 occurrences", "3-5"),
        ("6--10", "6-10"),
        ("11 or more", "11+"),
    )
    result: list[str] = []
    for title, field in groups:
        if field in {"single", "3-5"}:
            result.append(r"    \midrule")
        row = _item(data, field) if field == "overall" else _item(data, "strata", field)
        good = int(number(row, "correct"))
        size = int(number(row, "agreed"))
        result.append(
            _line(
                [
                    title,
                    f"{good:,}/{size:,}",
                    _pct(row["precision"]),
                    _pct(row["test_precision"]),
                ]
            )
        )
    return "\n".join(result)


def _archived(audit: Row, name: str, metric: str) -> str:
    code = name + "_cttscap" if name == PAL else name
    return _pct(_item(audit, "saved_ct2", code, "metrics", metric)["fraction"])


def _new(local: Row, key: str, metric: str) -> tuple[str, str]:
    if key not in local:
        return "--", "--"
    m = _item(local, key, "metrics", metric)
    return _pct(_item(m, "selected")["fraction"]), _pct(m["mean"])


def _score(local: Row, stem: str, metric: str) -> str:
    if metric != "regular" or stem + "ctts5" not in local:
        return MEASURE[metric]
    r = _item(local, stem + "ctts5")
    ceilings = cast(list[int], r["representable"])
    assert len(set(ceilings)) == 1
    n = _item(r, "metrics", "regular", "selected")["n"]
    return f"Key ({ceilings[0]}/{n})"


def _pallotto_six(extension: Row) -> tuple[str, str]:
    """Compare the same 130-type split as the recorded 5-gram runs."""
    if "orders" not in extension:
        return "--", "--"
    result = _item(extension, "orders", "sources", "ctts6_pallotto_1628")
    assert result["types"] == 130
    runs = [number(row, "key") for row in cast(list[Row], result["runs"])]
    assert len(runs) == 3
    index = int(number(result, "selected")) - 1
    return _pct(runs[index]), _pct(fmean(runs))


def _tool(audit: Row, name: str, variant: str, metric: str, extension: Row) -> str:
    local = _item(audit, "local")
    stem = f"{name}_{variant}_"
    f, mean = _new(local, stem + "ctts5", metric)
    s, six_mean = _new(local, stem + "ctts6", metric)
    on = _new(local, stem + "ct25_language_null1", metric)[0]
    off = _new(local, stem + "ct25_language_null0", metric)[0]
    flat = _new(local, stem + "ct25_uniform_null0", metric)[0]
    if variant == "standard" and metric in ("key", "character"):
        if name == ZOD:
            off = _archived(audit, name, metric)
        else:
            f, mean = _new(_item(audit, "saved_ctts"), name, metric)
            on = _archived(audit, name, metric)
    if name == PAL and variant == "standard":
        s, six_mean = _pallotto_six(extension)
    label = _name(name) if metric != "types" else ""
    if name == ZOD:
        label = "Zodiac (340)" if variant == "standard" else "Zodiac (408)"
    return _line([label, _score(local, stem, metric), f, mean, s, six_mean, on, off, flat])


def _tools(audit: Row, extension: Row) -> str:
    captions = {
        0: r"A. Unigram or supplied boundaries. Both tools use 130 types on \cipher{Pallotto}.",
        4: r"B. Regular two-digit elements from the reference segmentation, excluding nulls.",
        8: r"C. Agreement with joint EM on the fitting text. Boundaries are given.",
    }
    lines: list[str] = []
    for i, mode in enumerate(MODES):
        if i in captions:
            lines.append(r"    \midrule")
            lines.append(r"    \multicolumn{9}{@{}l}{\textbf{" + captions[i] + r"}} \\")
        lines.append(_tool(audit, *mode, extension))
    return "\n".join(lines)


def paper_rows(audit: Row) -> dict[str, str]:
    """Prepare the appendix panels from checked counts, tool runs and fitted pairs.

    Args:
        audit: Saved-receipt results.

    Examples:
        >>> _pct(0.5), _pct(None)
        ('50.0', '--')
    """
    return {
        "cuts": "\n".join(_artificial(audit, k) for k in ("l4", "l5")),
        "entries": "\n".join(_historical(audit, k) for k in ("ceva", "morosini", NUN, ACC, PAL)),
        "inventory": "\n".join(
            _inventory(audit, k) for k in ("copiale", "borg", ZOD, "sforza", "bazin")
        ),
        "tools": _tools(audit, _item(audit, "extension")),
        "calibration": _agreement(audit),
        "stress": _stress(audit),
        **diagnostic_panels(_item(audit, "extension")),
    }
