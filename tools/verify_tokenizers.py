"""Compare Route A (PCRE2-JIT) and Route B (zero-regex C++ FSM) against official
scispaCy en_core_sci_lg 0.5.4 tokenizer on all 254 parity docs (7,894 tokens).
"""

from __future__ import annotations

import argparse
import ctypes as c
import json
import os
import pathlib
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import spacy
from spacy.attrs import IS_SPACE, LOWER, NORM, ORTH, PREFIX, SHAPE, SPACY, SUFFIX

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BUILD_DIR = PROJECT_ROOT / "build"

ROCM_BIN = pathlib.Path(os.environ.get("ROCM_PATH", r"C:\Program Files\AMD\ROCm\7.1")) / "bin"
if ROCM_BIN.exists():
    os.add_dll_directory(str(ROCM_BIN))
os.add_dll_directory(str(BUILD_DIR))


class TokenSpan(c.Structure):
    _fields_ = [
        ("byte_start", c.c_uint32),
        ("byte_end", c.c_uint32),
        ("orth_h", c.c_uint64),
        ("norm_h", c.c_uint64),
        ("prefix_h", c.c_uint64),
        ("suffix_h", c.c_uint64),
        ("shape_h", c.c_uint64),
        ("lower_h", c.c_uint64),
        ("spacy", c.c_uint8),
        ("is_space", c.c_uint8),
        ("row_id", c.c_int32),
    ]


class TextResult(c.Structure):
    _fields_ = [
        ("n_docs", c.c_int32),
        ("total_tokens", c.c_int32),
        ("doc_offsets", c.POINTER(c.c_uint32)),
        ("byte_starts", c.POINTER(c.c_uint32)),
        ("byte_ends", c.POINTER(c.c_uint32)),
        ("feats", c.POINTER(c.c_uint64)),
        ("orths", c.POINTER(c.c_uint64)),
        ("lowers", c.POINTER(c.c_uint64)),
        ("row_ids", c.POINTER(c.c_int32)),
        ("is_space", c.POINTER(c.c_uint8)),
        ("tag_ids", c.POINTER(c.c_int32)),
        ("pos_ids", c.POINTER(c.c_int32)),
        ("morph_ids", c.POINTER(c.c_int32)),
        ("heads", c.POINTER(c.c_int32)),
        ("dep_ids", c.POINTER(c.c_int32)),
        ("sent_starts", c.POINTER(c.c_int8)),
        ("ent_iob", c.POINTER(c.c_uint8)),
        ("lemma_hashes", c.POINTER(c.c_uint64)),
        ("tok_ms", c.c_double),
        ("infer_ms", c.c_double),
        ("total_ms", c.c_double),
        ("dense_ms", c.c_double),
        ("transition_ms", c.c_double),
        ("h2d_d2h_ms", c.c_double),
    ]


def iob_to_spans(iob: np.ndarray) -> set[tuple[int, int]]:
    sp = set()
    cur = None
    for i, v in enumerate(iob):
        if v == 3:
            if cur is not None:
                sp.add((cur, i))
            cur = i
        elif v == 1:
            if cur is None:
                cur = i
        else:
            if cur is not None:
                sp.add((cur, i))
                cur = None
    if cur is not None:
        sp.add((cur, len(iob)))
    return sp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    args = p.parse_args()

    parity_texts = json.loads((DATA_DIR / "parity_texts.json").read_text(encoding="utf-8"))
    bench_texts = json.loads((DATA_DIR / "bench_texts.json").read_text(encoding="utf-8"))

    nlp = spacy.load(args.model_dir)
    ref_docs = list(nlp.pipe(parity_texts, batch_size=32))

    # Measure Python spaCy tokenizer speed on bench_texts (1T)
    t0 = time.perf_counter()
    _ = [nlp.make_doc(t) for t in bench_texts]
    spacy_tok_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    bdocs = [nlp.make_doc(t) for t in bench_texts]
    for d in bdocs:
        _ = d.to_array([ORTH, NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE, LOWER])
    spacy_tok_feat_ms = (time.perf_counter() - t0) * 1000
    total_btoks = sum(len(d) for d in bdocs)
    print(f"Python spaCy Tokenizer (1T, {len(bench_texts)} docs / {total_btoks} toks):")
    print(f"  make_doc only      : {spacy_tok_ms:7.2f} ms | {total_btoks/(spacy_tok_ms/1000):9,.0f} tok/s")
    print(f"  make_doc + to_array: {spacy_tok_feat_ms:7.2f} ms | {total_btoks/(spacy_tok_feat_ms/1000):9,.0f} tok/s\n")

    lib = c.CDLL(str(BUILD_DIR / "sci_lg_cpu.dll"))
    lib.sci_lg_create.argtypes = [c.c_char_p, c.c_char_p, c.c_char_p, c.c_int32, c.c_int32]
    lib.sci_lg_create.restype = c.c_void_p
    lib.sci_lg_destroy.argtypes = [c.c_void_p]
    lib.sci_lg_has_tokenizer.argtypes = [c.c_void_p]
    lib.sci_lg_has_tokenizer.restype = c.c_int32
    lib.sci_lg_run_texts.argtypes = [
        c.c_void_p, c.c_int32, c.c_int32, c.c_int32, c.c_int32,
        c.c_int32, c.POINTER(c.c_char_p), c.POINTER(c.c_uint32), c.POINTER(TextResult),
    ]
    lib.sci_lg_run_texts.restype = c.c_int32
    lib.sci_lg_free_text_result.argtypes = [c.POINTER(TextResult)]
    lib.sci_lg_last_error.argtypes = [c.c_void_p]
    lib.sci_lg_last_error.restype = c.c_char_p

    eng = lib.sci_lg_create(
        str(DATA_DIR / "sci_lg_native.bin").encode("utf-8"),
        b"",
        str(DATA_DIR / "sci_lg_key2row.idx").encode("utf-8"),
        8,
        0,
    )
    assert eng and lib.sci_lg_has_tokenizer(eng), "Engine/tokenizer init failed"

    enc = [t.encode("utf-8") for t in parity_texts]
    c_ptrs = (c.c_char_p * len(enc))(*enc)
    c_lens = (c.c_uint32 * len(enc))(*(len(b) for b in enc))

    for mode, name in [(0, "Route A (pcre2-jit)"), (1, "Route B (fast C++ FSM)")]:
        res = TextResult()
        rc = lib.sci_lg_run_texts(eng, mode, 1, 0, 0, len(enc), c_ptrs, c_lens, c.byref(res))
        if rc != 0:
            print(name, "ERROR:", rc, lib.sci_lg_last_error(eng))
            continue

        exact_split_docs = 0
        exact_feat_docs = 0
        feat_mismatches = []
        split_diffs = []
        tp = fp = fn = 0
        tag_ok = tag_tot = 0
        for d_idx, rd in enumerate(ref_docs):
            s = int(res.doc_offsets[d_idx])
            e = int(res.doc_offsets[d_idx + 1])
            btxt = enc[d_idx]
            got_toks = [btxt[res.byte_starts[i] : res.byte_ends[i]].decode("utf-8", errors="replace") for i in range(s, e)]
            ref_toks = [t.text for t in rd]
            if got_toks == ref_toks:
                exact_split_docs += 1
                arr = rd.to_array([ORTH, NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE, LOWER]) if len(rd) else np.zeros((0, 8), dtype=np.uint64)
                all_f_ok = True
                for j in range(len(rd)):
                    k = s + j
                    got_orth = int(res.orths[k])
                    got_norm = int(res.feats[k * 6 + 0])
                    got_pre = int(res.feats[k * 6 + 1])
                    got_suf = int(res.feats[k * 6 + 2])
                    got_shp = int(res.feats[k * 6 + 3])
                    got_spa = int(res.feats[k * 6 + 4])
                    got_issp = int(res.feats[k * 6 + 5])
                    got_low = int(res.lowers[k])
                    ref_row = [int(x) for x in arr[j]]
                    got_row = [got_orth, got_norm, got_pre, got_suf, got_shp, got_spa, got_issp, got_low]
                    if got_row != ref_row:
                        all_f_ok = False
                        if len(feat_mismatches) < 10:
                            fnames = ["ORTH", "NORM", "PRE", "SUF", "SHP", "SPACY", "IS_SP", "LOWER"]
                            bad_f = [fn for fn, gv, rv in zip(fnames, got_row, ref_row) if gv != rv]
                            feat_mismatches.append((d_idx, ref_toks[j], bad_f, rd[j].norm_, rd[j].shape_))
                    ref_tag_s = rd[j].tag_
                    got_tag_i = int(res.tag_ids[k])
                    tag_tot += 1
                    # Compare tag via label lookup
                    if ref_tag_s == "_SP" and got_tag_i == 49:
                        tag_ok += 1
                    elif got_tag_i < len(nlp.get_pipe("tagger").labels) and nlp.get_pipe("tagger").labels[got_tag_i] == ref_tag_s:
                        tag_ok += 1
                if all_f_ok:
                    exact_feat_docs += 1
                ref_ents = {(en.start, en.end) for en in rd.ents}
                got_iob = np.array([res.ent_iob[i] for i in range(s, e)], dtype=np.uint8)
                got_ents = iob_to_spans(got_iob)
                tp += len(ref_ents & got_ents)
                fp += len(got_ents - ref_ents)
                fn += len(ref_ents - got_ents)
            else:
                split_diffs.append((d_idx, ref_toks, got_toks))
                ref_ents_txt = {(en.text,) for en in rd.ents}
                got_iob = np.array([res.ent_iob[i] for i in range(s, e)], dtype=np.uint8)
                got_ents_txt = {(btxt[res.byte_starts[s+a]:res.byte_ends[s+b-1]].decode("utf-8", errors="replace"),) for a, b in iob_to_spans(got_iob)}
                tp += len(ref_ents_txt & got_ents_txt)
                fp += len(got_ents_txt - ref_ents_txt)
                fn += len(ref_ents_txt - got_ents_txt)

        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 1.0
        print(f"=== {name} ===")
        print(f"  Exact split docs   : {exact_split_docs}/{len(ref_docs)} ({100*exact_split_docs/len(ref_docs):.2f}%)")
        print(f"  Exact 8-feat docs  : {exact_feat_docs}/{len(ref_docs)} ({100*exact_feat_docs/len(ref_docs):.2f}%)")
        print(f"  Raw-text NER F1    : {100*f1:.2f}% (P={100*prec:.2f}% R={100*rec:.2f}%)")
        if tag_tot:
            print(f"  TAG (matched docs) : {100*tag_ok/tag_tot:.2f}% ({tag_ok}/{tag_tot})")
        if split_diffs:
            print(f"  Split diffs ({len(split_diffs)} docs), first 8:")
            for d_idx, rt, gt in split_diffs[:8]:
                print(f"    doc#{d_idx}: {parity_texts[d_idx][:90]!r}")
                print(f"      ref: {rt[:20]}")
                print(f"      got: {gt[:20]}")
        if feat_mismatches:
            print(f"  Feature mismatches (sample {len(feat_mismatches)}):")
            for x in feat_mismatches[:8]:
                print(f"    doc#{x[0]} tok={x[1]!r} bad={x[2]} ref_norm={x[3]!r} ref_shape={x[4]!r}")
        lib.sci_lg_free_text_result(c.byref(res))

    lib.sci_lg_destroy(eng)


if __name__ == "__main__":
    main()
