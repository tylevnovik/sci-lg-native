"""Full parity verification, L4 accuracy evaluation, and cross-backend benchmark
for sci-lg-native vs official en_core_sci_lg 0.5.4 (spaCy 3.7.5).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics as st
import struct
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import spacy

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def resolve_model_dir(model_dir: str | None) -> pathlib.Path:
    if model_dir:
        return pathlib.Path(model_dir).resolve()
    env_dir = os.environ.get("SCI_LG_MODEL_DIR")
    if env_dir:
        return pathlib.Path(env_dir).resolve()
    return spacy.util.get_package_path("en_core_sci_lg") / "en_core_sci_lg-0.5.4"

sys.path.insert(0, str(PROJECT_ROOT / "python"))
from sci_lg_native import (
    BACKEND_CPU_FP32,
    BACKEND_CPU_INT8_ALL,
    BACKEND_CPU_INT8_MIXED,
    BACKEND_CUDA_FP32,
    BACKEND_GPU_FP16,
    BACKEND_GPU_FP32,
    PIPE_FULL,
    PIPE_NER_ONLY,
    PIPE_TAG_ONLY,
    SciLgNativeEngine,
)

BACKEND_NAMES = {
    BACKEND_CPU_FP32: "CPU_FP32",
    BACKEND_CPU_INT8_ALL: "CPU_INT8_ALL",
    BACKEND_CPU_INT8_MIXED: "CPU_INT8_MIXED",
    BACKEND_GPU_FP32: "GPU_FP32",
    BACKEND_GPU_FP16: "GPU_FP16",
    BACKEND_CUDA_FP32: "CUDA_FP32",
}


def load_corpus(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    assert raw[:8] == b"SCILGC01"
    n_docs, total, has_refs, _ = struct.unpack_from("<IIII", raw, 8)
    off = 24
    offsets = np.frombuffer(raw, dtype="<u4", count=n_docs + 1, offset=off).copy()
    off += offsets.nbytes
    feats = np.frombuffer(raw, dtype="<u8", count=total * 6, offset=off).reshape(total, 6).copy()
    off += feats.nbytes
    orths = np.frombuffer(raw, dtype="<u8", count=total, offset=off).copy()
    off += orths.nbytes
    lowers = np.frombuffer(raw, dtype="<u8", count=total, offset=off).copy()
    off += lowers.nbytes
    row_ids = np.frombuffer(raw, dtype="<i4", count=total, offset=off).copy()
    off += row_ids.nbytes
    flags = np.frombuffer(raw, dtype="<u1", count=total, offset=off).copy()
    off += flags.nbytes

    d = {
        "n_docs": n_docs,
        "total": total,
        "offsets": offsets,
        "feats": feats,
        "orths": orths,
        "lowers": lowers,
        "row_ids": row_ids,
        "is_space": flags,
    }
    if has_refs:
        d["ref_tag"] = np.frombuffer(raw, dtype="<i4", count=total, offset=off).copy(); off += total * 4
        d["ref_pos"] = np.frombuffer(raw, dtype="<i4", count=total, offset=off).copy(); off += total * 4
        d["ref_morph"] = np.frombuffer(raw, dtype="<i4", count=total, offset=off).copy(); off += total * 4
        d["ref_head"] = np.frombuffer(raw, dtype="<i4", count=total, offset=off).copy(); off += total * 4
        d["ref_dep"] = np.frombuffer(raw, dtype="<i4", count=total, offset=off).copy(); off += total * 4
        d["ref_sent"] = np.frombuffer(raw, dtype="<i1", count=total, offset=off).copy(); off += total * 1
        d["ref_iob"] = np.frombuffer(raw, dtype="<u1", count=total, offset=off).copy(); off += total * 1
        d["ref_lemma"] = np.frombuffer(raw, dtype="<u8", count=total, offset=off).copy(); off += total * 8
        d["ref_tensor"] = np.frombuffer(raw, dtype="<f4", count=total * 96, offset=off).reshape(total, 96).copy()
    return d


def iob_to_spans(iob: np.ndarray, offsets: np.ndarray) -> list[set[tuple[int, int]]]:
    spans_per_doc = []
    for d in range(len(offsets) - 1):
        s, e = int(offsets[d]), int(offsets[d + 1])
        sp = set()
        cur = None
        for i in range(s, e):
            v = int(iob[i])
            if v == 3:  # B
                if cur is not None:
                    sp.add((cur, i))
                cur = i
            elif v == 1:  # I
                if cur is None:
                    cur = i
            else:
                if cur is not None:
                    sp.add((cur, i))
                    cur = None
        if cur is not None:
            sp.add((cur, e))
        spans_per_doc.append(sp)
    return spans_per_doc


def evaluate_backend(eng: SciLgNativeEngine, pcorp: dict, backend: int, verbose_diffs: bool = False) -> dict:
    out, tm = eng.run_arrays(
        pcorp["offsets"],
        pcorp["feats"],
        pcorp["orths"],
        pcorp["lowers"],
        pcorp["row_ids"],
        pcorp["is_space"],
        backend=backend,
        pipeline=PIPE_FULL,
        return_tokvecs=True,
    )
    diff = np.abs(out["tokvecs"] - pcorp["ref_tensor"])
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    tot = pcorp["total"]
    tag_acc = float((out["tag_ids"] == pcorp["ref_tag"]).mean())
    pos_acc = float((out["pos_ids"] == pcorp["ref_pos"]).mean())
    morph_acc = float((out["morph_ids"] == pcorp["ref_morph"]).mean())
    uas = float((out["heads"] == pcorp["ref_head"]).mean())
    las = float(((out["heads"] == pcorp["ref_head"]) & (out["dep_ids"] == pcorp["ref_dep"])).mean())
    sent_acc = float((out["sent_starts"] == pcorp["ref_sent"]).mean())
    iob_tok = float((out["ent_iob"] == pcorp["ref_iob"]).mean())

    ref_spans = iob_to_spans(pcorp["ref_iob"], pcorp["offsets"])
    pred_spans = iob_to_spans(out["ent_iob"], pcorp["offsets"])
    tp = fp = fn = exact_docs = 0
    for rs, ps in zip(ref_spans, pred_spans):
        if rs == ps:
            exact_docs += 1
        tp += len(rs & ps)
        fp += len(ps - rs)
        fn += len(rs - ps)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 1.0

    # NER_ONLY uses the independent encoder, with device-side BILUO on ROCm.
    out_ner, _ = eng.run_arrays(
        pcorp["offsets"],
        pcorp["feats"],
        pcorp["orths"],
        pcorp["lowers"],
        pcorp["row_ids"],
        pcorp["is_space"],
        backend=backend,
        pipeline=PIPE_NER_ONLY,
        return_tokvecs=False,
    )
    ner_only_iob_match = float((out_ner["ent_iob"] == out["ent_iob"]).mean())

    if verbose_diffs:
        for field, arr, ref in [
            ("TAG", out["tag_ids"], pcorp["ref_tag"]),
            ("POS", out["pos_ids"], pcorp["ref_pos"]),
            ("MORPH", out["morph_ids"], pcorp["ref_morph"]),
            ("HEAD", out["heads"], pcorp["ref_head"]),
            ("DEP", out["dep_ids"], pcorp["ref_dep"]),
            ("SENT", out["sent_starts"], pcorp["ref_sent"]),
            ("IOB", out["ent_iob"], pcorp["ref_iob"]),
        ]:
            bad = np.where(arr != ref)[0]
            if len(bad):
                print(f"    [{BACKEND_NAMES[backend]}] {field} diffs: {len(bad)}/{tot}, first 5 indices: {bad[:5].tolist()}")
                for idx in bad[:3]:
                    print(f"      tok#{idx}: got={int(arr[idx])} ref={int(ref[idx])}")

    # Score the predicted tags from this backend. Never fill an unknown
    # attribute-ruler lemma from the reference, even when it would match.
    lemmas = {}
    if "tokens" in pcorp:
        matched = 0
        for k, text in enumerate(pcorp["tokens"]):
            got = eng.lemmatize(text, int(out["pos_ids"][k]), int(out["morph_ids"][k]),
                                int(out["lemma_hashes"][k]))
            matched += got == pcorp["lemmas"][k]
        lemmas = {"lemma_acc": 100 * matched / tot, "lemma_matches": matched, "lemma_total": tot}

    return {
        "backend": BACKEND_NAMES[backend],
        **lemmas,
        "tensor_max_err": max_err,
        "tensor_mean_err": mean_err,
        "tag_acc": tag_acc * 100,
        "pos_acc": pos_acc * 100,
        "morph_acc": morph_acc * 100,
        "uas": uas * 100,
        "las": las * 100,
        "sent_acc": sent_acc * 100,
        "ner_iob_acc": iob_tok * 100,
        "ner_p": prec * 100,
        "ner_r": rec * 100,
        "ner_f1": f1 * 100,
        "ner_exact_docs": f"{exact_docs}/{len(ref_spans)}",
        "ner_only_vs_full": ner_only_iob_match * 100,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-dir",
        default=None,
        help="Path to extracted en_core_sci_lg-0.5.4 directory (or set SCI_LG_MODEL_DIR)",
    )
    p.add_argument("--parity-only", action="store_true", help="Skip spaCy baseline & E2E timing")
    args = p.parse_args()
    model_root = resolve_model_dir(args.model_dir)

    pcorp = load_corpus(DATA_DIR / "parity_corpus.bin")
    bcorp = load_corpus(DATA_DIR / "bench_corpus.bin")
    bench_texts = json.loads((DATA_DIR / "bench_texts.json").read_text(encoding="utf-8"))
    print(f"Parity corpus: {pcorp['n_docs']} docs, {pcorp['total']} tokens")
    print(f"Bench  corpus: {bcorp['n_docs']} docs, {bcorp['total']} tokens")

    t0 = time.perf_counter()
    eng = SciLgNativeEngine(
        n_threads=8,
        enable_gpu=True,
        tokenizer_model_dir=model_root,
    )
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"Native engine loaded in {load_ms:.1f} ms | ROCm: {eng.has_gpu} | CUDA: {eng.has_cuda}")
    if not (eng.has_gpu or eng.has_cuda):
        print("  GPU error:", eng.last_error)

    print("\n=== 1. Parity & L4 Accuracy vs Official spaCy 3.7.5 FP32 ===")
    backends = [BACKEND_CPU_FP32, BACKEND_CPU_INT8_MIXED, BACKEND_CPU_INT8_ALL]
    if eng.has_gpu:
        backends += [BACKEND_GPU_FP32, BACKEND_GPU_FP16]
    if eng.has_cuda:
        backends.append(BACKEND_CUDA_FP32)

    parity_meta = json.loads((DATA_DIR / "parity_meta.json").read_text(encoding="utf-8"))
    parity_texts = json.loads((DATA_DIR / "parity_texts.json").read_text(encoding="utf-8"))
    if len(parity_meta) != pcorp["n_docs"] or len(parity_texts) != pcorp["n_docs"]:
        raise ValueError("Reference document count mismatch")
    pcorp["tokens"], pcorp["lemmas"] = [], []
    for d, txt in enumerate(parity_texts):
        s, e = int(pcorp["offsets"][d]), int(pcorp["offsets"][d + 1])
        doc = eng.nlp_tok.make_doc(txt)
        if len(doc) != e - s or len(parity_meta[d]["lemmas"]) != e - s:
            raise ValueError(f"Reference token count mismatch in document {d}")
        if any(t.orth != int(pcorp["orths"][s + j]) for j, t in enumerate(doc)):
            raise ValueError(f"Reference token mismatch in document {d}")
        pcorp["tokens"].extend(t.text for t in doc)
        pcorp["lemmas"].extend(parity_meta[d]["lemmas"])

    results = []
    for be in backends:
        r = evaluate_backend(eng, pcorp, be, verbose_diffs=(be in (BACKEND_CPU_FP32, BACKEND_GPU_FP32, BACKEND_CUDA_FP32)))
        results.append(r)
        print(
            f"  {r['backend']:14s} | maxErr={r['tensor_max_err']:.2e} meanErr={r['tensor_mean_err']:.2e} | "
            f"TAG={r['tag_acc']:6.2f}% POS={r['pos_acc']:6.2f}% MORPH={r['morph_acc']:6.2f}% | "
            f"LEMMA={r['lemma_matches']}/{r['lemma_total']} ({r['lemma_acc']:.2f}%) | "
            f"UAS={r['uas']:6.2f}% LAS={r['las']:6.2f}% SENT={r['sent_acc']:6.2f}% | "
            f"NER-F1={r['ner_f1']:6.2f}% (P={r['ner_p']:.2f} R={r['ner_r']:.2f} docs={r['ner_exact_docs']})"
        )

    if args.parity_only:
        (PROJECT_ROOT / "data" / "eval_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        eng.close()
        return

    # 3. Official spaCy baseline benchmark on bench_texts (first 512 docs to keep runtime crisp)
    sub_texts = bench_texts[:512]
    print(f"\n=== 2. Official spaCy Baseline (512 docs, single-core) ===")
    nlp_ref = spacy.load(str(model_root))
    sub_toks = sum(len(d) for d in [nlp_ref.make_doc(t) for t in sub_texts])
    for label, pipes, bs in [
        ("spaCy FULL bs=1", nlp_ref.pipe_names, 1),
        ("spaCy FULL bs=32", nlp_ref.pipe_names, 32),
        ("spaCy FULL bs=128", nlp_ref.pipe_names, 128),
        ("spaCy NER_ONLY bs=32", ["ner"], 32),
        ("spaCy NER_ONLY bs=128", ["ner"], 128),
    ]:
        with nlp_ref.select_pipes(enable=pipes):
            _ = list(nlp_ref.pipe(sub_texts[:32], batch_size=min(bs, 32)))
            ts = []
            for _ in range(2):
                t0 = time.perf_counter()
                _ = list(nlp_ref.pipe(sub_texts, batch_size=bs))
                ts.append((time.perf_counter() - t0) * 1000)
            med = st.median(ts)
            print(f"  {label:24s}: {med:7.1f} ms | {sub_toks/(med/1000):9,.0f} tok/s")

    # 4. Python End-to-End (spaCy Tokenizer + Native Engine) on full 2,048 docs
    print(f"\n=== 3. Python E2E (spaCy Tokenizer + Native Engine, {bcorp['n_docs']} docs / {bcorp['total']} toks) ===")
    for be in backends:
        for pname, pipe in [("FULL", PIPE_FULL), ("NER_ONLY", PIPE_NER_ONLY), ("TAG_ONLY", PIPE_TAG_ONLY)]:
            _ = eng.run_texts(bench_texts[:64], backend=be, pipeline=pipe)
            ts = []
            last_tm = None
            for _ in range(3):
                t0 = time.perf_counter()
                _, last_tm = eng.run_texts(bench_texts, backend=be, pipeline=pipe)
                ts.append((time.perf_counter() - t0) * 1000)
            med = st.median(ts)
            print(
                f"  E2E {BACKEND_NAMES[be]:14s} {pname:8s}: {med:7.1f} ms | {bcorp['total']/(med/1000):9,.0f} tok/s "
                f"(engine={last_tm['total_ms']:.1f}ms: dense={last_tm['dense_ms']:.1f}, xfer={last_tm['h2d_d2h_ms']:.1f}, trans={last_tm['transition_ms']:.1f})"
            )

    (PROJECT_ROOT / "data" / "eval_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    eng.close()


if __name__ == "__main__":
    main()
