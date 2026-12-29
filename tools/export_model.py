"""Export official en_core_sci_lg 0.5.4 into a compact single-file binary bundle
(data/sci_lg_native.bin) plus a CSR compact hash index (data/sci_lg_key2row.idx).

Reads ONLY from the existing Codex model directory; never modifies it.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import struct
import sys
from typing import Any

import numpy as np
import spacy
import spacy.lang.char_classes as cc
import spacy.lang.norm_exceptions as ne
import spacy.symbols as syms
import srsly

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def resolve_model_dir(model_dir: str | None) -> pathlib.Path:
    if model_dir:
        return pathlib.Path(model_dir).resolve()
    env_dir = os.environ.get("SCI_LG_MODEL_DIR")
    if env_dir:
        return pathlib.Path(env_dir).resolve()
    return spacy.util.get_package_path("en_core_sci_lg") / "en_core_sci_lg-0.5.4"

MAGIC = b"SCILGN01"
FORMAT_VERSION = 1

# Must match spacy.strings.hash_string
def hash_str(s: str, vocab) -> int:
    if not s:
        return 0
    return int(vocab.strings.add(s))


def align64(buf: bytearray) -> None:
    rem = len(buf) & 63
    if rem:
        buf.extend(b"\x00" * (64 - rem))


def pack_f32(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype="<f4")
    return a.tobytes()


def is_base_form_en(pos_str: str, morph_str: str) -> bool:
    """Exact mirror of spacy.lang.en.lemmatizer.EnglishLemmatizer.is_base_form."""
    univ_pos = pos_str.lower()
    m = {}
    if morph_str and morph_str != "_":
        for item in morph_str.split("|"):
            if "=" in item:
                k, v = item.split("=", 1)
                m[k] = v
    if univ_pos == "noun" and m.get("Number") == "Sing":
        return True
    if univ_pos == "verb" and m.get("VerbForm") == "Inf":
        return True
    if (
        univ_pos == "verb"
        and m.get("VerbForm") == "Fin"
        and m.get("Tense") == "Pres"
        and m.get("Number") is None
    ):
        return True
    if univ_pos == "adj" and m.get("Degree") == "Pos":
        return True
    if m.get("VerbForm") == "Inf":
        return True
    if m.get("VerbForm") == "None":
        return True
    if m.get("Degree") == "Pos":
        return True
    return False


def build_key2row_idx(source: pathlib.Path, target: pathlib.Path) -> None:
    N = 4_087_446
    BUCKETS = 1 << 20
    if target.exists():
        return
    table = srsly.read_msgpack(source)
    assert len(table) == N
    keys = np.fromiter(table.keys(), dtype="<u8", count=N)
    rows = np.fromiter(table.values(), dtype="<u4", count=N)
    del table
    groups = (keys & (BUCKETS - 1)).astype(np.int32)
    order = np.argsort(groups, kind="stable")
    offsets = np.empty(BUCKETS + 1, dtype="<u4")
    offsets[0] = 0
    np.cumsum(np.bincount(groups, minlength=BUCKETS), out=offsets[1:])
    with target.open("wb") as f:
        offsets.tofile(f)
        keys[order].tofile(f)
        rows[order].tofile(f)


def _py_regex_to_pcre2(rx: str) -> str:
    """Convert Python \\uXXXX and \\UXXXXXXXX escapes to PCRE2 \\x{XXXX} syntax."""
    rx = re.sub(r"\\U([0-9A-Fa-f]{8})", lambda m: f"\\x{{{m.group(1).lstrip('0') or '0'}}}", rx)
    rx = re.sub(r"\\u([0-9A-Fa-f]{4})", lambda m: f"\\x{{{m.group(1).lstrip('0') or '0'}}}", rx)
    return rx


def _parse_char_class_ranges(cls_str: str) -> list[list[int]]:
    """Decode a Python regex char-class body (without outer []) into sorted merged [lo, hi] ranges."""
    s = re.sub(r"\\U([0-9A-Fa-f]{8})", lambda m: chr(int(m.group(1), 16)), cls_str)
    s = re.sub(r"\\u([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), s)
    ranges: list[list[int]] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\\" and i + 1 < n:
            c1 = ord(s[i + 1]); i += 2
        else:
            c1 = ord(s[i]); i += 1
        if i + 1 < n and s[i] == "-" and s[i + 1] != "]":
            i += 1
            if s[i] == "\\" and i + 1 < n:
                c2 = ord(s[i + 1]); i += 2
            else:
                c2 = ord(s[i]); i += 1
            ranges.append([min(c1, c2), max(c1, c2)])
        else:
            ranges.append([c1, c1])
    ranges.sort()
    merged: list[list[int]] = []
    for lo, hi in ranges:
        if merged and lo <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _build_unicode_ranges(pred) -> list[list[int]]:
    ranges: list[list[int]] = []
    in_r = False
    start = 0
    for cp in range(0x110000):
        # Skip surrogates
        if 0xD800 <= cp <= 0xDFFF:
            if in_r:
                ranges.append([start, cp - 1])
                in_r = False
            continue
        ok = pred(chr(cp))
        if ok and not in_r:
            start = cp; in_r = True
        elif not ok and in_r:
            ranges.append([start, cp - 1]); in_r = False
    if in_r:
        ranges.append([start, 0x10FFFF])
    return ranges


def _export_tokenizer_and_unicode(model_root: pathlib.Path, vocab) -> tuple[dict, dict, dict, dict]:
    tok_raw = srsly.read_msgpack(model_root / "tokenizer")
    prefix_p2 = _py_regex_to_pcre2(tok_raw["prefix_search"])
    suffix_p2 = _py_regex_to_pcre2(tok_raw["suffix_search"])
    infix_p2 = _py_regex_to_pcre2(tok_raw["infix_finditer"])

    # Clean the known spaCy quirk in suffix_search where '(?:...|...|)' is concatenated inside [...]
    # Wait: keep exact Python behavior first; we also emit cleaned suffix_pcre2 if needed during verification.
    exceptions_out: dict[str, list[dict[str, str]]] = {}
    for k, parts in tok_raw["exceptions"].items():
        if not isinstance(k, str):
            continue
        items = []
        for d in parts:
            orth = d.get(65, d.get("ORTH", ""))
            norm = d.get(67, d.get("NORM", ""))
            entry = {"orth": str(orth)}
            if norm != "":
                entry["norm"] = str(norm)
            items.append(entry)
        exceptions_out[k] = items

    # Currency & units as plain unescaped strings (longest first for greedy matching)
    currencies = sorted({s.replace("\\$", "$") for s in cc.LIST_CURRENCY if s}, key=lambda x: (-len(x), x))
    # Fix missing '|' between Russian тб and Arabic كم in spaCy's UNITS string
    units_raw = cc.UNITS.replace("тбكم", "тб|كم")
    units = sorted({u for u in units_raw.split("|") if u}, key=lambda x: (-len(x), x))
    icon_ranges = _parse_char_class_ranges(cc.CONCAT_ICONS)
    alpha_lower_ranges = _parse_char_class_ranges(cc.ALPHA_LOWER)
    alpha_upper_ranges = _parse_char_class_ranges(cc.ALPHA_UPPER)
    alpha_ranges_cc = _parse_char_class_ranges(cc.ALPHA)
    quote_cps = sorted({ord(q.replace("\\'", "'")) for q in cc.LIST_QUOTES if q} | {ord("’")})

    tok_meta = {
        "prefix_pcre2": prefix_p2,
        "suffix_pcre2": suffix_p2,
        "infix_pcre2": infix_p2,
        "exceptions": exceptions_out,
        "currencies": currencies,
        "units": units,
        "icon_ranges": icon_ranges,
        "cc_alpha_lower_ranges": alpha_lower_ranges,
        "cc_alpha_upper_ranges": alpha_upper_ranges,
        "cc_alpha_ranges": alpha_ranges_cc,
        "quote_cps": quote_cps,
    }

    symbols_by_str = {str(k): str(int(v)) for k, v in syms.IDS.items()}
    base_norms = {str(k): str(v) for k, v in ne.BASE_NORMS.items()}

    # Compact Python-compatible Unicode tables for word_shape, is_space, lower()
    # Cover BMP + supplementary planes in one pass
    alpha_r = _build_unicode_ranges(str.isalpha)
    upper_r = _build_unicode_ranges(str.isupper)
    lower_r = _build_unicode_ranges(str.islower)
    digit_r = _build_unicode_ranges(str.isdigit)
    space_r = _build_unicode_ranges(str.isspace)
    # Ask the exporting Python runtime which characters count as a cased
    # neighbour of capital sigma and which ones it skips (e.g. combining marks).
    # U+0345 is both cased and ignorable. The latter takes priority.
    cased_r = _build_unicode_ranges(lambda c: (c + "Σ").lower().endswith("ς"))
    ignored_r = _build_unicode_ranges(
        lambda c: not (c + "Σ").lower().endswith("ς") and ("A" + c + "Σ").lower().endswith("ς")
    )
    # Single-codepoint lowercase mapping (fast table for BMP & supplementary)
    upper_to_lower: list[list[int]] = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        lo = ch.lower()
        if lo != ch and len(lo) == 1:
            upper_to_lower.append([cp, ord(lo)])

    uni_meta = {
        "alpha_ranges": alpha_r,
        "upper_ranges": upper_r,
        "lower_ranges": lower_r,
        "digit_ranges": digit_r,
        "space_ranges": space_r,
        "cased_ranges": cased_r,
        "case_ignorable_ranges": ignored_r,
        "upper_to_lower": upper_to_lower,
    }
    return tok_meta, symbols_by_str, base_norms, uni_meta


def build_proj_i8_vectors(
    vectors_path: pathlib.Path,
    w_main: np.ndarray,
    w_ner: np.ndarray,
    out_path: pathlib.Path,
    chunk_rows: int = 50_000,
) -> None:
    """Pre-project 600k x 200 FP32 static vectors through main/ner static_w (96x200)
    and quantize each 96-dim row symmetrically to INT8 + FP32 scale.

    Output binary layout (120,000,064 B for 600k rows):
      [0..7]   b"SCIVPI8\\x00"
      [8..23]  <IIII: version=1, rows, dim=96, flags=3
      [24..55] <QQQQ: main_q_off, main_s_off, ner_q_off, ner_s_off
      [56..63] 8B reserved (0)
      data: main_q(rows*96 int8), main_s(rows f32), ner_q(rows*96 int8), ner_s(rows f32)
    """
    raw = vectors_path.read_bytes()
    hdr_len = int.from_bytes(raw[8:10], "little")
    data_off = 10 + hdr_len
    rows = 600_000
    dim = 96
    vec = np.frombuffer(raw, dtype="<f4", count=rows * 200, offset=data_off).reshape(rows, 200)

    w_main_t = np.ascontiguousarray(w_main.T, dtype=np.float32)  # (200, 96)
    w_ner_t = np.ascontiguousarray(w_ner.T, dtype=np.float32)    # (200, 96)

    main_q = np.empty((rows, dim), dtype=np.int8)
    main_s = np.empty(rows, dtype="<f4")
    ner_q = np.empty((rows, dim), dtype=np.int8)
    ner_s = np.empty(rows, dtype="<f4")

    for s in range(0, rows, chunk_rows):
        e = min(rows, s + chunk_rows)
        vc = vec[s:e]

        pm = vc @ w_main_t
        sm = np.maximum(np.max(np.abs(pm), axis=1) / 127.0, 1e-12).astype("<f4")
        main_q[s:e] = np.clip(np.rint(pm / sm[:, None]), -127, 127).astype(np.int8)
        main_s[s:e] = sm

        pn = vc @ w_ner_t
        sn = np.maximum(np.max(np.abs(pn), axis=1) / 127.0, 1e-12).astype("<f4")
        ner_q[s:e] = np.clip(np.rint(pn / sn[:, None]), -127, 127).astype(np.int8)
        ner_s[s:e] = sn

    main_q_off = 64
    main_s_off = main_q_off + rows * dim
    ner_q_off = main_s_off + rows * 4
    ner_s_off = ner_q_off + rows * dim

    header = bytearray(64)
    header[0:8] = b"SCIVPI8\x00"
    struct.pack_into("<IIII", header, 8, 1, rows, dim, 3)
    struct.pack_into("<QQQQ", header, 24, main_q_off, main_s_off, ner_q_off, ner_s_off)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(main_q.tobytes())
        f.write(main_s.tobytes())
        f.write(ner_q.tobytes())
        f.write(ner_s.tobytes())


def resolve_lemma_exceptions(lem, pos: str, entries) -> dict[str, str]:
    """Store the winning form, using spaCy's rule/index/exception ordering.

    Morphology-dependent base forms are checked before this table at runtime.
    Empty morphology here deliberately bypasses that shortcut for these POS.
    """
    words = sorted(word for word, forms in entries.items() if forms)
    if not words:
        return {}
    doc = spacy.tokens.Doc(lem.vocab, words=words)
    result = {}
    for token in doc:
        token.pos_ = pos.upper()
        result[token.text] = lem.rule_lemmatize(token)[0]
    return result


def export_model(
    model_root: pathlib.Path,
    out_path: pathlib.Path,
    idx_path: pathlib.Path,
    vectors_out: pathlib.Path,
    vectors_proj_i8_out: pathlib.Path | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    vectors_out.parent.mkdir(parents=True, exist_ok=True)
    build_key2row_idx(model_root / "vocab" / "key2row", idx_path)

    src_vectors = model_root / "vocab" / "vectors"
    if not vectors_out.exists() or vectors_out.stat().st_size != src_vectors.stat().st_size:
        shutil.copy2(src_vectors, vectors_out)

    # Load model directly (need full strings for lemmatizer lookup table keys & rule strings)
    nlp = spacy.load(str(model_root))
    vocab = nlp.vocab

    def add_tok2vec_section(pipe_name: str, expected_tables: int, expected_static_in: int) -> dict[str, Any]:
        pipe = nlp.get_pipe(pipe_name)
        model = pipe.model
        hash_embeds = []
        maxouts = []
        layernorms = []
        static_w = None
        for node in model.walk():
            if node.name == "hashembed":
                hash_embeds.append(
                    (
                        int(node.attrs["column"]),
                        int(node.attrs["seed"]),
                        np.ascontiguousarray(node.get_param("E"), dtype="<f4"),
                    )
                )
            elif node.name == "static_vectors":
                static_w = np.ascontiguousarray(node.get_param("W"), dtype="<f4")
            elif node.name == "maxout":
                W = np.ascontiguousarray(node.get_param("W"), dtype="<f4")
                b = np.ascontiguousarray(node.get_param("b"), dtype="<f4")
                # W: (96, 3, nI) -> (288, nI), b: (96, 3) -> (288,)
                nO, nP, nI = W.shape
                assert nO == 96 and nP == 3
                maxouts.append((W.reshape(nO * nP, nI), b.reshape(nO * nP)))
            elif node.name == "layernorm":
                G = np.ascontiguousarray(node.get_param("G"), dtype="<f4")
                b = np.ascontiguousarray(node.get_param("b"), dtype="<f4")
                layernorms.append((G, b))

        hash_embeds.sort(key=lambda x: x[0])
        assert len(hash_embeds) == expected_tables
        assert static_w is not None and static_w.shape == (96, 200)
        assert len(maxouts) == 5 and len(layernorms) == 5
        assert maxouts[0][0].shape == (288, expected_static_in)
        for i in range(1, 5):
            assert maxouts[i][0].shape == (288, 288)
        return {
            "hash_embeds": hash_embeds,
            "static_w": static_w,
            "embed_maxout_w": maxouts[0][0],
            "embed_maxout_b": maxouts[0][1],
            "embed_ln_g": layernorms[0][0],
            "embed_ln_b": layernorms[0][1],
            "cnn_w": [maxouts[i][0] for i in range(1, 5)],
            "cnn_b": [maxouts[i][1] for i in range(1, 5)],
            "cnn_ln_g": [layernorms[i][0] for i in range(1, 5)],
            "cnn_ln_b": [layernorms[i][1] for i in range(1, 5)],
        }

    t2v_main = add_tok2vec_section("tok2vec", 6, 672)
    t2v_ner = add_tok2vec_section("ner", 4, 480)

    # Tagger
    tagger = nlp.get_pipe("tagger")
    tag_labels = list(tagger.labels)
    assert len(tag_labels) == 49
    tag_softmax = [n for n in tagger.model.walk() if n.name == "softmax"][0]
    tag_w = np.ascontiguousarray(tag_softmax.get_param("W"), dtype="<f4")
    tag_b = np.ascontiguousarray(tag_softmax.get_param("b"), dtype="<f4")
    assert tag_w.shape == (49, 96) and tag_b.shape == (49,)
    tag_to_id = {s: i for i, s in enumerate(tag_labels)}
    # Extra tags that can be emitted by attribute_ruler (e.g. '_SP')
    def intern_tag(s: str) -> int:
        if s not in tag_to_id:
            tag_to_id[s] = len(tag_labels)
            tag_labels.append(s)
        return tag_to_id[s]
    intern_tag("_SP")

    # Parser weights & moves
    parser = nlp.get_pipe("parser")
    p_tok2vec_linear = None
    p_precomp = None
    p_upper = None
    for n in parser.model.walk():
        if n.name == "linear":
            W = n.get_param("W")
            if W.shape == (128, 96):
                p_tok2vec_linear = (
                    np.ascontiguousarray(W, dtype="<f4"),
                    np.ascontiguousarray(n.get_param("b"), dtype="<f4"),
                )
            elif W.shape == (90, 128):
                p_upper = (
                    np.ascontiguousarray(W, dtype="<f4"),
                    np.ascontiguousarray(n.get_param("b"), dtype="<f4"),
                )
        elif n.name == "precomputable_affine":
            W = np.ascontiguousarray(n.get_param("W"), dtype="<f4")  # (8, 128, 3, 128)
            b = np.ascontiguousarray(n.get_param("b"), dtype="<f4")  # (128, 3)
            pad = np.ascontiguousarray(n.get_param("pad"), dtype="<f4")  # (1, 8, 128, 3)
            assert W.shape == (8, 128, 3, 128) and b.shape == (128, 3) and pad.shape == (1, 8, 128, 3)
            p_precomp = (W.reshape(3072, 128), b.reshape(384), pad.reshape(8, 384))
    assert p_tok2vec_linear and p_precomp and p_upper

    # NER weights & moves
    ner = nlp.get_pipe("ner")
    n_tok2vec_linear = None
    n_precomp = None
    n_upper = None
    for n in ner.model.walk():
        if n.name == "linear":
            W = n.get_param("W")
            if W.shape == (128, 96):
                n_tok2vec_linear = (
                    np.ascontiguousarray(W, dtype="<f4"),
                    np.ascontiguousarray(n.get_param("b"), dtype="<f4"),
                )
            elif W.shape == (6, 128):
                n_upper = (
                    np.ascontiguousarray(W, dtype="<f4"),
                    np.ascontiguousarray(n.get_param("b"), dtype="<f4"),
                )
        elif n.name == "precomputable_affine":
            W = np.ascontiguousarray(n.get_param("W"), dtype="<f4")  # (3, 128, 3, 128)
            b = np.ascontiguousarray(n.get_param("b"), dtype="<f4")  # (128, 3)
            pad = np.ascontiguousarray(n.get_param("pad"), dtype="<f4")  # (1, 3, 128, 3)
            assert W.shape == (3, 128, 3, 128) and b.shape == (128, 3) and pad.shape == (1, 3, 128, 3)
            n_precomp = (W.reshape(1152, 128), b.reshape(384), pad.reshape(3, 384))
    assert n_tok2vec_linear and n_precomp and n_upper

    # Parser moves (90)
    dep_labels: list[str] = [""]
    dep_to_id: dict[str, int] = {"": 0}

    def intern_dep(s: str) -> int:
        if s not in dep_to_id:
            dep_to_id[s] = len(dep_labels)
            dep_labels.append(s)
        return dep_to_id[s]

    intern_dep("ROOT")
    intern_dep("dep")
    intern_dep("subtok")

    move_map_parser = {"S": 0, "D": 1, "L": 2, "R": 3, "B": 4}
    parser_moves = []
    for i in range(parser.moves.n_moves):
        name = parser.moves.get_class_name(i)
        if "-" in name:
            mv, lbl = name.split("-", 1)
        else:
            mv, lbl = name, ""
        mv_type = move_map_parser[mv]
        lid = intern_dep(lbl)
        if "||" in lbl:
            base_l, head_l = lbl.split("||", 1)
            is_deco = 1
            base_id = intern_dep(base_l)
            head_id = intern_dep(head_l)
        else:
            is_deco = 0
            base_id = lid
            head_id = -1
        parser_moves.append((mv_type, lid, is_deco, base_id, head_id))
    assert len(parser_moves) == 90
    dep_hashes = [hash_str(s, vocab) for s in dep_labels]

    # NER moves (6)
    move_map_ner = {"M": 0, "B": 1, "I": 2, "L": 3, "U": 4, "O": 5}
    ner_moves = []
    for i in range(ner.moves.n_moves):
        name = ner.moves.get_class_name(i)
        if "-" in name:
            mv, lbl = name.split("-", 1)
        else:
            mv, lbl = name, ""
        ner_moves.append((move_map_ner[mv], hash_str(lbl, vocab)))
    assert len(ner_moves) == 6

    # AttributeRuler compilation
    ar = nlp.get_pipe("attribute_ruler")
    pos_labels: list[str] = [""]
    pos_to_id: dict[str, int] = {"": 0}
    morph_labels: list[str] = [""]
    morph_to_id: dict[str, int] = {"": 0}

    def intern_pos(s: str) -> int:
        if s not in pos_to_id:
            pos_to_id[s] = len(pos_labels)
            pos_labels.append(s)
        return pos_to_id[s]

    def intern_morph(s: str) -> int:
        if s == "_":
            s = ""
        if s not in morph_to_id:
            morph_to_id[s] = len(morph_labels)
            morph_labels.append(s)
        return morph_to_id[s]

    def expand_lower_spec(val: Any) -> list[str] | None:
        if val is None:
            return None
        if isinstance(val, str):
            return [val]
        if isinstance(val, dict):
            if "IN" in val:
                return list(val["IN"])
            if "REGEX" in val:
                rx = val["REGEX"]
                if rx == "^n'?t$":
                    return ["nt", "n't"]
                if rx == "^n[ou]thin'$":
                    return ["nothin'", "nuthin'"]
                if rx == "^y'?$":
                    return ["y", "y'"]
                raise ValueError(f"Unhandled LOWER regex: {rx}")
        raise ValueError(f"Unhandled LOWER spec: {val}")

    def expand_tag_spec(val: Any) -> list[int] | None:
        if val is None:
            return None
        if isinstance(val, str):
            return [tag_to_id[val]] if val in tag_to_id else []
        if isinstance(val, dict) and "IN" in val:
            return [tag_to_id[t] for t in val["IN"] if t in tag_to_id]
        raise ValueError(f"Unhandled TAG spec: {val}")

    # Each rule exported as:
    # rule_id, length (1 or 2), target_idx (0 or 1),
    # has_pos, out_pos_id, has_morph, out_morph_id, has_lemma, out_lemma_hash, out_lemma_str_idx,
    # tok0: tag_id (-1 any), lower_hash (0 any), has_is_space, is_space_val
    # tok1: tag_id (-1 any), lower_hash (0 any), has_is_space, is_space_val
    ar_rules_1: list[tuple] = []
    ar_rules_2: list[tuple] = []
    lemma_str_table: list[str] = [""]
    lemma_str_to_id: dict[str, int] = {"": 0}

    def intern_lemma_str(s: str) -> int:
        if s not in lemma_str_to_id:
            lemma_str_to_id[s] = len(lemma_str_table)
            lemma_str_table.append(s)
        return lemma_str_to_id[s]

    skipped_dep = 0
    for rule_id, entry in enumerate(ar.patterns):
        attrs = entry["attrs"]
        target_idx = int(entry.get("index", 0))
        if "DEP" in attrs or "TAG" in attrs:
            # Check if any non-DEP rule sets DEP or TAG
            pass
        has_pos = 1 if "POS" in attrs else 0
        out_pos_id = intern_pos(attrs["POS"]) if has_pos else 0
        has_morph = 1 if "MORPH" in attrs else 0
        out_morph_id = intern_morph(attrs["MORPH"]) if has_morph else 0
        has_lemma = 1 if "LEMMA" in attrs else 0
        out_lemma_hash = hash_str(attrs["LEMMA"], vocab) if has_lemma else 0
        out_lemma_sid = intern_lemma_str(attrs["LEMMA"]) if has_lemma else 0
        has_tag = 1 if "TAG" in attrs else 0
        out_tag_id = intern_tag(attrs["TAG"]) if has_tag else -1
        if "DEP" in attrs:
            # Only triggered by DEP rule 177 which requires non-empty DEP (always dead before parser)
            has_dep_rule = all("DEP" in t for pat in entry["patterns"] for t in pat)
            assert has_dep_rule, f"Unexpected DEP output rule: {entry}"
            skipped_dep += 1
            continue

        for pat in entry["patterns"]:
            if any("DEP" in t for t in pat):
                # AttributeRuler executes before parser when token.dep == 0 ("").
                skipped_dep += 1
                continue
            assert len(pat) in (1, 2), f"Unexpected AR length: {entry}"
            t0 = pat[0]
            t0_tags = expand_tag_spec(t0.get("TAG"))
            t0_lowers = expand_lower_spec(t0.get("LOWER"))
            t0_has_sp = 1 if "IS_SPACE" in t0 else 0
            t0_sp_val = int(bool(t0.get("IS_SPACE", False)))
            if t0_tags is None:
                t0_tags = [-1]
            if t0_lowers is None:
                t0_lowers_h = [0]
            else:
                t0_lowers_h = [hash_str(s, vocab) for s in t0_lowers]

            if len(pat) == 1:
                for tg in t0_tags:
                    for lw in t0_lowers_h:
                        ar_rules_1.append(
                            (
                                rule_id,
                                tg,
                                lw,
                                t0_has_sp,
                                t0_sp_val,
                                has_pos,
                                out_pos_id,
                                has_morph,
                                out_morph_id,
                                has_lemma,
                                out_lemma_sid,
                                out_lemma_hash,
                                has_tag,
                                out_tag_id,
                            )
                        )
            else:
                t1 = pat[1]
                t1_tags = expand_tag_spec(t1.get("TAG"))
                t1_lowers = expand_lower_spec(t1.get("LOWER"))
                t1_has_sp = 1 if "IS_SPACE" in t1 else 0
                t1_sp_val = int(bool(t1.get("IS_SPACE", False)))
                if t1_tags is None:
                    t1_tags = [-1]
                if t1_lowers is None:
                    t1_lowers_h = [0]
                else:
                    t1_lowers_h = [hash_str(s, vocab) for s in t1_lowers]
                for tg0 in t0_tags:
                    for lw0 in t0_lowers_h:
                        for tg1 in t1_tags:
                            for lw1 in t1_lowers_h:
                                ar_rules_2.append(
                                    (
                                        rule_id,
                                        target_idx,
                                        tg0,
                                        lw0,
                                        t0_has_sp,
                                        t0_sp_val,
                                        tg1,
                                        lw1,
                                        t1_has_sp,
                                        t1_sp_val,
                                        has_pos,
                                        out_pos_id,
                                        has_morph,
                                        out_morph_id,
                                        has_lemma,
                                        out_lemma_sid,
                                        out_lemma_hash,
                                    )
                                )

    print(
        f"AR compiled: {len(ar_rules_1)} 1-tok rules, {len(ar_rules_2)} 2-tok rules, "
        f"{skipped_dep} dead DEP rules skipped, {len(pos_labels)} POS, {len(morph_labels)} MORPH"
    )
    pos_hashes = [hash_str(s, vocab) for s in pos_labels]
    morph_hashes = [hash_str(s, vocab) for s in morph_labels]
    tag_hashes = [hash_str(s, vocab) for s in tag_labels]

    # Precompute is_base_form[pos_id * n_morph + morph_id]
    n_pos = len(pos_labels)
    n_morph = len(morph_labels)
    is_base = np.zeros((n_pos, n_morph), dtype=np.uint8)
    for pid, ps in enumerate(pos_labels):
        for mid, ms in enumerate(morph_labels):
            if is_base_form_en(ps, ms):
                is_base[pid, mid] = 1

    # Export Lemmatizer tables for univ_pos in ["adj", "noun", "verb", "punct", "adv"]
    lem = nlp.get_pipe("lemmatizer")
    lem_rules_tbl = lem.lookups.get_table("lemma_rules", {})
    lem_exc_tbl = lem.lookups.get_table("lemma_exc", {})
    lem_idx_tbl = lem.lookups.get_table("lemma_index", {})

    lem_pos_names = ["adj", "noun", "verb", "punct", "adv"]
    lem_export = []
    for pname in lem_pos_names:
        ph = hash_str(pname, vocab)
        rules = [[str(a), str(b)] for a, b in lem_rules_tbl.get(ph, [])]
        exc = resolve_lemma_exceptions(lem, pname, lem_exc_tbl.get(ph, {}))
        index = sorted(set(str(w) for w in lem_idx_tbl.get(ph, [])))
        lem_export.append({"pos": pname, "rules": rules, "exc": exc, "index": index})

    # Verify vectors path & offset
    vectors_path = model_root / "vocab" / "vectors"
    raw_hdr = vectors_path.read_bytes()[:256]
    hdr_len = int.from_bytes(raw_hdr[8:10], "little")
    vectors_data_offset = 10 + hdr_len
    assert vectors_data_offset == 128

    # Serialize metadata JSON + binary blob
    blob = bytearray()
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "vectors_path": vectors_out.name,
        "vectors_data_offset": vectors_data_offset,
        "vectors_rows": 600_000,
        "vectors_cols": 200,
        "idx_path": idx_path.name,
        "idx_keys": 4_087_446,
        "idx_buckets": 1 << 20,
        "tag_labels": tag_labels,
        "tag_hashes": [str(h) for h in tag_hashes],
        "pos_labels": pos_labels,
        "pos_hashes": [str(h) for h in pos_hashes],
        "morph_labels": morph_labels,
        "morph_hashes": [str(h) for h in morph_hashes],
        "dep_labels": dep_labels,
        "dep_hashes": [str(h) for h in dep_hashes],
        "dep_root_id": dep_to_id["ROOT"],
        "dep_subtok_id": dep_to_id["subtok"],
        "lemma_strings": lemma_str_table,
        "parser_moves": parser_moves,
        "ner_moves": ner_moves,
        "ar_rules_1": [list(r) for r in ar_rules_1],
        "ar_rules_2": [list(r) for r in ar_rules_2],
        "lemmatizer": lem_export,
        "tensors": {},
    }

    def put_tensor(name: str, arr: np.ndarray) -> None:
        align64(blob)
        off = len(blob)
        raw = arr.tobytes()
        blob.extend(raw)
        manifest["tensors"][name] = {
            "offset": off,
            "bytes": len(raw),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }

    # Main tok2vec
    for i, (col, seed, E) in enumerate(t2v_main["hash_embeds"]):
        put_tensor(f"t2v.emb.{i}", E)
    manifest["t2v_emb_meta"] = [
        {"col": col, "seed": seed, "rows": int(E.shape[0])}
        for col, seed, E in t2v_main["hash_embeds"]
    ]
    put_tensor("t2v.static_w", t2v_main["static_w"])
    put_tensor("t2v.embed_maxout_w", t2v_main["embed_maxout_w"])
    put_tensor("t2v.embed_maxout_b", t2v_main["embed_maxout_b"])
    put_tensor("t2v.embed_ln_g", t2v_main["embed_ln_g"])
    put_tensor("t2v.embed_ln_b", t2v_main["embed_ln_b"])
    for i in range(4):
        put_tensor(f"t2v.cnn.{i}.w", t2v_main["cnn_w"][i])
        put_tensor(f"t2v.cnn.{i}.b", t2v_main["cnn_b"][i])
        put_tensor(f"t2v.cnn.{i}.ln_g", t2v_main["cnn_ln_g"][i])
        put_tensor(f"t2v.cnn.{i}.ln_b", t2v_main["cnn_ln_b"][i])

    # Tagger
    put_tensor("tagger.w", tag_w)
    put_tensor("tagger.b", tag_b)

    # is_base_form lookup table
    put_tensor("ar.is_base_form", is_base)

    # Parser
    put_tensor("parser.t2v_w", p_tok2vec_linear[0])
    put_tensor("parser.t2v_b", p_tok2vec_linear[1])
    put_tensor("parser.pre_w", p_precomp[0])
    put_tensor("parser.pre_b", p_precomp[1])
    put_tensor("parser.pre_pad", p_precomp[2])
    put_tensor("parser.up_w", p_upper[0])
    put_tensor("parser.up_b", p_upper[1])

    # NER tok2vec
    for i, (col, seed, E) in enumerate(t2v_ner["hash_embeds"]):
        put_tensor(f"ner_t2v.emb.{i}", E)
    manifest["ner_t2v_emb_meta"] = [
        {"col": col, "seed": seed, "rows": int(E.shape[0])}
        for col, seed, E in t2v_ner["hash_embeds"]
    ]
    put_tensor("ner_t2v.static_w", t2v_ner["static_w"])
    put_tensor("ner_t2v.embed_maxout_w", t2v_ner["embed_maxout_w"])
    put_tensor("ner_t2v.embed_maxout_b", t2v_ner["embed_maxout_b"])
    put_tensor("ner_t2v.embed_ln_g", t2v_ner["embed_ln_g"])
    put_tensor("ner_t2v.embed_ln_b", t2v_ner["embed_ln_b"])
    for i in range(4):
        put_tensor(f"ner_t2v.cnn.{i}.w", t2v_ner["cnn_w"][i])
        put_tensor(f"ner_t2v.cnn.{i}.b", t2v_ner["cnn_b"][i])
        put_tensor(f"ner_t2v.cnn.{i}.ln_g", t2v_ner["cnn_ln_g"][i])
        put_tensor(f"ner_t2v.cnn.{i}.ln_b", t2v_ner["cnn_ln_b"][i])

    # NER head
    put_tensor("ner.t2v_w", n_tok2vec_linear[0])
    put_tensor("ner.t2v_b", n_tok2vec_linear[1])
    put_tensor("ner.pre_w", n_precomp[0])
    put_tensor("ner.pre_b", n_precomp[1])
    put_tensor("ner.pre_pad", n_precomp[2])
    put_tensor("ner.up_w", n_upper[0])
    put_tensor("ner.up_b", n_upper[1])

    # Export tokenizer rules, symbols, BASE_NORMS & Unicode tables for zero-Python native CLIs
    tok_meta, symbols_by_str, base_norms, uni_meta = _export_tokenizer_and_unicode(model_root, vocab)
    manifest["tokenizer"] = tok_meta
    manifest["symbols_by_str"] = symbols_by_str
    manifest["base_norms"] = base_norms
    manifest["unicode_tables"] = uni_meta

    # Write final binary:
    # [8B MAGIC][8B json_len][8B blob_offset][8B blob_len][32B reserved]
    # [json bytes padded to 64B][64B-aligned tensor blob]
    manifest_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    header_size = 64
    blob_offset = header_size + len(manifest_bytes)
    pad = (64 - (blob_offset & 63)) & 63
    blob_offset += pad

    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<QQQ", len(manifest_bytes), blob_offset, len(blob)))
        f.write(b"\x00" * 32)
        f.write(manifest_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.write(blob)

    print(
        f"Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB), "
        f"manifest={len(manifest_bytes)/1e3:.1f} KB, tensors={len(blob)/1e6:.2f} MB"
    )
    print(f"Index:   {idx_path} ({idx_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Vectors: {vectors_out} ({vectors_out.stat().st_size / 1e6:.2f} MB)")
    if vectors_proj_i8_out is not None:
        build_proj_i8_vectors(vectors_out, t2v_main["static_w"], t2v_ner["static_w"], vectors_proj_i8_out)
        print(f"Vectors (proj INT8): {vectors_proj_i8_out} ({vectors_proj_i8_out.stat().st_size:,} B)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-dir",
        default=None,
        help="Path to extracted en_core_sci_lg-0.5.4 directory (or set SCI_LG_MODEL_DIR)",
    )
    p.add_argument("--out", default=str(DATA_DIR / "sci_lg_native.bin"), help="Output model binary path")
    p.add_argument("--idx-out", default=str(DATA_DIR / "sci_lg_key2row.idx"), help="Output compact hash index path")
    p.add_argument("--vectors-out", default=str(DATA_DIR / "sci_lg_vectors.bin"), help="Output portable static vectors path")
    p.add_argument(
        "--vectors-proj-i8-out",
        default=str(DATA_DIR / "sci_lg_vectors_proj_i8.bin"),
        help="Output pre-projected INT8 vectors path",
    )
    args = p.parse_args()
    export_model(
        resolve_model_dir(args.model_dir),
        pathlib.Path(args.out),
        pathlib.Path(args.idx_out),
        pathlib.Path(args.vectors_out),
        pathlib.Path(args.vectors_proj_i8_out) if args.vectors_proj_i8_out else None,
    )
