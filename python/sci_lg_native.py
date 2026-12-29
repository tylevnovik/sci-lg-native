"""Thin Python ctypes wrapper and CLI for the native sci-lg-native C++/ROCm engine."""

from __future__ import annotations

import argparse
import ctypes as c
import json
import os
import pathlib
import struct
from typing import Any

import numpy as np
import spacy
from spacy.attrs import IS_SPACE, LOWER, NORM, ORTH, PREFIX, SHAPE, SPACY, SUFFIX

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
DATA_DIR = PROJECT_ROOT / "data"
ROCM_BIN = pathlib.Path(os.environ.get("ROCM_PATH", r"C:\Program Files\AMD\ROCm\7.1")) / "bin"

if ROCM_BIN.exists():
    os.add_dll_directory(str(ROCM_BIN))

BACKEND_CPU_FP32 = 0
BACKEND_CPU_INT8_ALL = 1
BACKEND_CPU_INT8_MIXED = 2
BACKEND_GPU_FP32 = 3
BACKEND_GPU_FP16 = 4
BACKEND_CUDA_FP32 = 5

PIPE_FULL = 0
PIPE_NER_ONLY = 1
PIPE_SYNTAX = 2
PIPE_TAG_ONLY = 3

_BACKEND_MAP = {
    "cpu_fp32": BACKEND_CPU_FP32,
    "cpu_int8": BACKEND_CPU_INT8_ALL,
    "cpu_int8_all": BACKEND_CPU_INT8_ALL,
    "cpu_int8_mixed": BACKEND_CPU_INT8_MIXED,
    "gpu_fp32": BACKEND_GPU_FP32,
    "gpu_fp16": BACKEND_GPU_FP16,
    "cuda_fp32": BACKEND_CUDA_FP32,
}

_PIPE_MAP = {
    "full": PIPE_FULL,
    "ner_only": PIPE_NER_ONLY,
    "syntax": PIPE_SYNTAX,
    "tag_only": PIPE_TAG_ONLY,
}


class _BatchInput(c.Structure):
    _fields_ = [
        ("n_docs", c.c_int32),
        ("total_tokens", c.c_int32),
        ("doc_offsets", c.POINTER(c.c_uint32)),
        ("feats", c.POINTER(c.c_uint64)),
        ("orths", c.POINTER(c.c_uint64)),
        ("lowers", c.POINTER(c.c_uint64)),
        ("row_ids", c.POINTER(c.c_int32)),
        ("is_space", c.POINTER(c.c_uint8)),
    ]


class _BatchOutput(c.Structure):
    _fields_ = [
        ("tag_ids", c.POINTER(c.c_int32)),
        ("pos_ids", c.POINTER(c.c_int32)),
        ("morph_ids", c.POINTER(c.c_int32)),
        ("heads", c.POINTER(c.c_int32)),
        ("dep_ids", c.POINTER(c.c_int32)),
        ("sent_starts", c.POINTER(c.c_int8)),
        ("ent_iob", c.POINTER(c.c_uint8)),
        ("lemma_hashes", c.POINTER(c.c_uint64)),
        ("tokvecs", c.POINTER(c.c_float)),
    ]


class _Timings(c.Structure):
    _fields_ = [
        ("total_ms", c.c_double),
        ("dense_ms", c.c_double),
        ("transition_ms", c.c_double),
        ("h2d_d2h_ms", c.c_double),
    ]


def _resolve_dll_path(dll_dir: pathlib.Path | str | None) -> pathlib.Path:
    candidates: list[pathlib.Path] = []
    if dll_dir is not None:
        candidates.append(pathlib.Path(dll_dir))
    candidates.extend([BUILD_DIR, PROJECT_ROOT])
    for d in candidates:
        p = d / "sci_lg_cpu.dll"
        if p.exists():
            os.add_dll_directory(str(d.resolve()))
            return p.resolve()
    searched = ", ".join(str(d) for d in candidates)
    raise FileNotFoundError(f"sci_lg_cpu.dll not found. Searched: {searched}")


def _resolve_model_dir(model_dir: pathlib.Path | str | None) -> pathlib.Path:
    if model_dir is not None:
        return pathlib.Path(model_dir).resolve()
    env_dir = os.environ.get("SCI_LG_MODEL_DIR")
    if env_dir:
        return pathlib.Path(env_dir).resolve()
    return spacy.util.get_package_path("en_core_sci_lg") / "en_core_sci_lg-0.5.4"


def _iob_to_entities(doc: Any, iob: np.ndarray) -> list[dict[str, Any]]:
    ents: list[dict[str, Any]] = []
    n = len(doc)
    cur_start: int | None = None

    def flush(end_idx: int) -> None:
        assert cur_start is not None
        span = doc[cur_start:end_idx]
        ents.append(
            {
                "text": span.text,
                "label": "ENTITY",
                "start": cur_start,
                "end": end_idx,
                "start_char": span.start_char,
                "end_char": span.end_char,
            }
        )

    for i in range(n):
        code = int(iob[i])
        if code == 3:  # B
            if cur_start is not None:
                flush(i)
            cur_start = i
        elif code == 1:  # I
            if cur_start is None:
                cur_start = i
        else:  # O (2) or unset (0)
            if cur_start is not None:
                flush(i)
                cur_start = None
    if cur_start is not None:
        flush(n)
    return ents


class SciLgNativeEngine:
    def __init__(
        self,
        model_bin: pathlib.Path | str = DATA_DIR / "sci_lg_native.bin",
        vectors_path: pathlib.Path | str = "",
        idx_path: pathlib.Path | str = DATA_DIR / "sci_lg_key2row.idx",
        n_threads: int = 8,
        enable_gpu: bool = True,
        tokenizer_model_dir: pathlib.Path | str | None = None,
        dll_dir: pathlib.Path | str | None = None,
    ) -> None:
        dll_path = _resolve_dll_path(dll_dir)
        self.lib = c.CDLL(str(dll_path))
        self.lib.sci_lg_create.argtypes = [c.c_char_p, c.c_char_p, c.c_char_p, c.c_int32, c.c_int32]
        self.lib.sci_lg_create.restype = c.c_void_p
        self.lib.sci_lg_destroy.argtypes = [c.c_void_p]
        self.lib.sci_lg_has_gpu.argtypes = [c.c_void_p]
        self.lib.sci_lg_has_gpu.restype = c.c_int32
        self._cuda_probe = getattr(self.lib, "sci_lg_has_cuda", None)
        if self._cuda_probe is not None:
            self._cuda_probe.argtypes = [c.c_void_p]
            self._cuda_probe.restype = c.c_int32
        self.lib.sci_lg_last_error.argtypes = [c.c_void_p]
        self.lib.sci_lg_last_error.restype = c.c_char_p
        self.lib.sci_lg_run_batch.argtypes = [
            c.c_void_p,
            c.c_int32,
            c.c_int32,
            c.POINTER(_BatchInput),
            c.POINTER(_BatchOutput),
            c.POINTER(_Timings),
        ]
        self.lib.sci_lg_run_batch.restype = c.c_int32
        self.lib.sci_lg_lemmatize_token.argtypes = [
            c.c_void_p,
            c.c_char_p,
            c.c_int32,
            c.c_int32,
            c.c_uint64,
            c.c_char_p,
            c.c_int32,
        ]
        self.lib.sci_lg_lemmatize_token.restype = c.c_int32

        self.handle = self.lib.sci_lg_create(
            str(model_bin).encode("utf-8"),
            str(vectors_path).encode("utf-8") if vectors_path else b"",
            str(idx_path).encode("utf-8"),
            n_threads,
            1 if enable_gpu else 0,
        )
        if not self.handle:
            raise RuntimeError(f"Failed to initialize {dll_path}")

        # Load manifest for string label decoding & AR lemma lookup
        raw = pathlib.Path(model_bin).read_bytes()
        jlen, _, _ = struct.unpack_from("<QQQ", raw, 8)
        self.manifest = json.loads(raw[64 : 64 + jlen].decode("utf-8"))
        self.tag_labels: list[str] = self.manifest["tag_labels"]
        self.pos_labels: list[str] = self.manifest["pos_labels"]
        self.morph_labels: list[str] = self.manifest["morph_labels"]
        self.dep_labels: list[str] = self.manifest["dep_labels"]
        self._ar_lemma_hash_to_str: dict[int, str] = {}
        lemma_strings: list[str] = self.manifest.get("lemma_strings", [])
        for r in self.manifest.get("ar_rules_1", []):
            # [rule_id, tg, lw, h_sp, sp_v, h_pos, pos_id, h_m, m_id, h_lem, lem_sid, lem_hash, ...]
            if r[9] and 0 <= r[10] < len(lemma_strings):
                self._ar_lemma_hash_to_str[int(r[11])] = lemma_strings[r[10]]
        for r in self.manifest.get("ar_rules_2", []):
            # [rule_id, tidx, ..., h_pos, pos_id, h_m, m_id, h_lem, lem_sid, lem_hash]
            if r[14] and 0 <= r[15] < len(lemma_strings):
                self._ar_lemma_hash_to_str[int(r[16])] = lemma_strings[r[15]]

        self.nlp_tok = None
        if tokenizer_model_dir is not None:
            troot = pathlib.Path(tokenizer_model_dir)
            cfg = spacy.util.load_config(troot / "config.cfg")
            meta = spacy.util.get_model_meta(troot)
            self.nlp_tok = spacy.util.load_model_from_config(cfg, meta=meta)
            self.nlp_tok.select_pipes(enable=[])
            self.nlp_tok.tokenizer.from_disk(troot / "tokenizer")

    def __enter__(self) -> SciLgNativeEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def has_gpu(self) -> bool:
        """Whether the legacy ROCm GPU backends initialized."""
        return bool(self.lib.sci_lg_has_gpu(self.handle))

    @property
    def has_cuda(self) -> bool:
        """Whether the optional NVIDIA backend initialized on this engine."""
        return bool(self._cuda_probe and self._cuda_probe(self.handle))

    @property
    def last_error(self) -> str:
        return (self.lib.sci_lg_last_error(self.handle) or b"").decode("utf-8", errors="replace")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.sci_lg_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()

    def _tokenize_pack(
        self, texts: list[str]
    ) -> tuple[list[Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.nlp_tok is None:
            raise RuntimeError("Pass tokenizer_model_dir to SciLgNativeEngine() to process raw texts")
        docs = [self.nlp_tok.make_doc(t) for t in texts]
        offsets = np.zeros(len(docs) + 1, dtype=np.uint32)
        total = 0
        for i, d in enumerate(docs):
            total += len(d)
            offsets[i + 1] = total
        feats = np.empty((total, 6), dtype=np.uint64)
        orths = np.empty(total, dtype=np.uint64)
        lowers = np.empty(total, dtype=np.uint64)
        is_space = np.empty(total, dtype=np.uint8)
        cur = 0
        for d in docs:
            n = len(d)
            if n == 0:
                continue
            arr = d.to_array([ORTH, NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE, LOWER])
            orths[cur : cur + n] = arr[:, 0]
            feats[cur : cur + n, :] = arr[:, 1:7]
            lowers[cur : cur + n] = arr[:, 7]
            is_space[cur : cur + n] = arr[:, 6].astype(np.uint8)
            cur += n
        return docs, offsets, feats, orths, lowers, is_space

    def run_arrays(
        self,
        doc_offsets: np.ndarray,
        feats: np.ndarray,
        orths: np.ndarray,
        lowers: np.ndarray,
        row_ids: np.ndarray | None = None,
        is_space: np.ndarray | None = None,
        backend: int = BACKEND_CPU_FP32,
        pipeline: int = PIPE_FULL,
        return_tokvecs: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        if self._cuda_probe is None and (backend == BACKEND_CUDA_FP32 or pipeline == PIPE_TAG_ONLY):
            raise RuntimeError("Rebuild sci_lg_cpu.dll for CUDA or tag_only support")
        # Validate before narrowing, so a large or fractional index cannot
        # silently wrap into a different, valid-looking document boundary.
        doc_offsets = np.asarray(doc_offsets)
        if (doc_offsets.ndim != 1 or doc_offsets.size == 0 or doc_offsets.dtype.kind not in "iu" or
                doc_offsets[0] != 0 or np.any(doc_offsets[1:] < doc_offsets[:-1])):
            raise ValueError("doc_offsets must be nondecreasing integers starting at zero")
        n_docs = len(doc_offsets) - 1
        total = int(doc_offsets[-1])
        if total < 0 or total > np.iinfo(np.int32).max or n_docs > np.iinfo(np.int32).max:
            raise ValueError("Batch exceeds the int32 API")
        doc_offsets = np.ascontiguousarray(doc_offsets, dtype=np.uint32)
        feats = np.ascontiguousarray(feats, dtype=np.uint64)
        orths = np.ascontiguousarray(orths, dtype=np.uint64)
        lowers = np.ascontiguousarray(lowers, dtype=np.uint64)
        if row_ids is not None:
            row_ids = np.ascontiguousarray(row_ids, dtype=np.int32)
        if is_space is not None:
            is_space = np.ascontiguousarray(is_space, dtype=np.uint8)

        if (feats.shape not in ((total, 6), (total * 6,)) or
                orths.shape != (total,) or lowers.shape != (total,) or
                (row_ids is not None and row_ids.shape != (total,)) or
                (is_space is not None and is_space.shape != (total,))):
            raise ValueError("Inconsistent offsets, token count or feature layout")

        # Keep the raw output schema stable. Unused parser/NER buffers should
        # never expose uninitialized memory in subset pipelines.
        tags = np.zeros(total, dtype=np.int32)
        pos = np.zeros(total, dtype=np.int32)
        morph = np.zeros(total, dtype=np.int32)
        heads = np.zeros(total, dtype=np.int32)
        deps = np.zeros(total, dtype=np.int32)
        sents = np.zeros(total, dtype=np.int8)
        iob = np.zeros(total, dtype=np.uint8)
        lems = np.zeros(total, dtype=np.uint64)
        tokvecs = np.zeros((total, 96), dtype=np.float32) if return_tokvecs else None

        bi = _BatchInput(
            n_docs=n_docs,
            total_tokens=total,
            doc_offsets=doc_offsets.ctypes.data_as(c.POINTER(c.c_uint32)),
            feats=feats.ctypes.data_as(c.POINTER(c.c_uint64)),
            orths=orths.ctypes.data_as(c.POINTER(c.c_uint64)),
            lowers=lowers.ctypes.data_as(c.POINTER(c.c_uint64)),
            row_ids=row_ids.ctypes.data_as(c.POINTER(c.c_int32)) if row_ids is not None else None,
            is_space=is_space.ctypes.data_as(c.POINTER(c.c_uint8)) if is_space is not None else None,
        )
        bo = _BatchOutput(
            tag_ids=tags.ctypes.data_as(c.POINTER(c.c_int32)),
            pos_ids=pos.ctypes.data_as(c.POINTER(c.c_int32)),
            morph_ids=morph.ctypes.data_as(c.POINTER(c.c_int32)),
            heads=heads.ctypes.data_as(c.POINTER(c.c_int32)),
            dep_ids=deps.ctypes.data_as(c.POINTER(c.c_int32)),
            sent_starts=sents.ctypes.data_as(c.POINTER(c.c_int8)),
            ent_iob=iob.ctypes.data_as(c.POINTER(c.c_uint8)),
            lemma_hashes=lems.ctypes.data_as(c.POINTER(c.c_uint64)),
            tokvecs=tokvecs.ctypes.data_as(c.POINTER(c.c_float)) if tokvecs is not None else None,
        )
        tm = _Timings()
        rc = self.lib.sci_lg_run_batch(self.handle, backend, pipeline, c.byref(bi), c.byref(bo), c.byref(tm))
        if rc != 0:
            raise RuntimeError(f"sci_lg_run_batch failed (rc={rc}): {self.last_error}")

        out: dict[str, Any] = {
            "tag_ids": tags,
            "pos_ids": pos,
            "morph_ids": morph,
            "heads": heads,
            "dep_ids": deps,
            "sent_starts": sents,
            "ent_iob": iob,
            "lemma_hashes": lems,
        }
        if tokvecs is not None:
            out["tokvecs"] = tokvecs
        return out, {
            "total_ms": tm.total_ms,
            "dense_ms": tm.dense_ms,
            "transition_ms": tm.transition_ms,
            "h2d_d2h_ms": tm.h2d_d2h_ms,
        }

    def run_texts(
        self,
        texts: list[str],
        backend: int = BACKEND_CPU_FP32,
        pipeline: int = PIPE_FULL,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        _, offsets, feats, orths, lowers, is_space = self._tokenize_pack(texts)
        return self.run_arrays(
            offsets, feats, orths, lowers, None, is_space, backend=backend, pipeline=pipeline
        )

    def lemmatize(self, text: str, pos_id: int, morph_id: int, ar_lemma_hash: int = 0) -> str:
        if ar_lemma_hash:
            hit = self._ar_lemma_hash_to_str.get(int(ar_lemma_hash))
            if hit is not None:
                return hit
            if self.nlp_tok is not None and int(ar_lemma_hash) in self.nlp_tok.vocab.strings:
                return str(self.nlp_tok.vocab.strings[int(ar_lemma_hash)])
        tb = text.encode("utf-8")
        cap = max(256, len(tb) * 2 + 16)
        buf = c.create_string_buffer(cap)
        n = self.lib.sci_lg_lemmatize_token(
            self.handle, tb, int(pos_id), int(morph_id), int(ar_lemma_hash), buf, cap
        )
        if n < 0:
            return text.lower()
        return buf.value.decode("utf-8", errors="replace")

    def extract_entities(
        self,
        texts: list[str],
        backend: int | None = None,
        pipeline: int = PIPE_NER_ONLY,
    ) -> list[list[dict[str, Any]]]:
        """Batch-extract ENTITY mentions from raw strings."""
        if backend is None:
            backend = BACKEND_GPU_FP32 if self.has_gpu else BACKEND_CPU_INT8_ALL
        docs, offsets, feats, orths, lowers, is_space = self._tokenize_pack(texts)
        out, _ = self.run_arrays(
            offsets, feats, orths, lowers, None, is_space, backend=backend, pipeline=pipeline
        )
        iob_all = out["ent_iob"]
        results: list[list[dict[str, Any]]] = []
        for d_idx, doc in enumerate(docs):
            s, e = int(offsets[d_idx]), int(offsets[d_idx + 1])
            results.append(_iob_to_entities(doc, iob_all[s:e]))
        return results

    def annotate(
        self,
        texts: list[str],
        backend: int = BACKEND_CPU_FP32,
        pipeline: int = PIPE_FULL,
        include_lemmas: bool = True,
    ) -> list[dict[str, Any]]:
        """Run full, syntax, tag_only or ner_only and return structured Python dicts."""
        docs, offsets, feats, orths, lowers, is_space = self._tokenize_pack(texts)
        out, _ = self.run_arrays(
            offsets, feats, orths, lowers, None, is_space, backend=backend, pipeline=pipeline
        )
        run_syntax = pipeline in (PIPE_FULL, PIPE_SYNTAX)
        run_ner = pipeline in (PIPE_FULL, PIPE_NER_ONLY)
        iob_names = {0: "", 1: "I", 2: "O", 3: "B"}

        results: list[dict[str, Any]] = []
        for d_idx, (text, doc) in enumerate(zip(texts, docs)):
            s, e = int(offsets[d_idx]), int(offsets[d_idx + 1])
            tokens: list[dict[str, Any]] = []
            for j, tok in enumerate(doc):
                k = s + j
                item: dict[str, Any] = {"text": tok.text}
                if run_syntax or pipeline == PIPE_TAG_ONLY:
                    pid = int(out["pos_ids"][k])
                    tid = int(out["tag_ids"][k])
                    mid = int(out["morph_ids"][k])
                    item["pos"] = self.pos_labels[pid] if 0 <= pid < len(self.pos_labels) else ""
                    item["tag"] = self.tag_labels[tid] if 0 <= tid < len(self.tag_labels) else ""
                    item["morph"] = self.morph_labels[mid] if 0 <= mid < len(self.morph_labels) else ""
                    if run_syntax:
                        did = int(out["dep_ids"][k])
                        item["dep"] = self.dep_labels[did] if 0 <= did < len(self.dep_labels) else ""
                        item["head"] = j + int(out["heads"][k])
                        ss = int(out["sent_starts"][k])
                        item["is_sent_start"] = True if ss == 1 else (False if ss == -1 else None)
                    if include_lemmas:
                        item["lemma"] = self.lemmatize(tok.text, pid, mid, int(out["lemma_hashes"][k]))
                if run_ner:
                    item["ent_iob"] = iob_names.get(int(out["ent_iob"][k]), "O")
                tokens.append(item)
            ents = _iob_to_entities(doc, out["ent_iob"][s:e]) if run_ner else []
            results.append({"text": text, "tokens": tokens, "entities": ents})
        return results


def _main() -> None:
    p = argparse.ArgumentParser(description="Run sci-lg-native inference from the command line.")
    p.add_argument("--model-dir", default=None, help="Path to extracted en_core_sci_lg-0.5.4 (or SCI_LG_MODEL_DIR)")
    p.add_argument("--model-bin", default=str(DATA_DIR / "sci_lg_native.bin"), help="Path to sci_lg_native.bin")
    p.add_argument("--idx", default=str(DATA_DIR / "sci_lg_key2row.idx"), help="Path to sci_lg_key2row.idx")
    p.add_argument("--vectors", default="", help="Override the static vector file")
    p.add_argument("--dll-dir", default=None, help="Directory containing sci_lg_cpu.dll (auto-detected if omitted)")
    p.add_argument("--backend", default="cpu_fp32", choices=sorted(_BACKEND_MAP.keys()))
    p.add_argument("--pipe", default="full", choices=sorted(_PIPE_MAP.keys()))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--json", action="store_true", help="Output JSON instead of readable table")
    p.add_argument("--text", action="append", required=True, help="Input English text (repeatable)")
    args = p.parse_args()

    backend = _BACKEND_MAP[args.backend]
    pipeline = _PIPE_MAP[args.pipe]
    use_gpu = backend in (BACKEND_GPU_FP32, BACKEND_GPU_FP16, BACKEND_CUDA_FP32)
    model_dir = _resolve_model_dir(args.model_dir)

    with SciLgNativeEngine(
        model_bin=args.model_bin,
        vectors_path=args.vectors,
        idx_path=args.idx,
        n_threads=args.threads,
        enable_gpu=use_gpu,
        tokenizer_model_dir=model_dir,
        dll_dir=args.dll_dir,
    ) as eng:
        docs = eng.annotate(args.text, backend=backend, pipeline=pipeline)

    if args.json:
        print(json.dumps(docs, ensure_ascii=False, indent=2))
        return

    for idx, d in enumerate(docs):
        print(f"=== Doc {idx} ({args.backend}, {args.pipe}) ===")
        print("Text:", d["text"])
        if pipeline in (PIPE_FULL, PIPE_NER_ONLY):
            print("Entities:", [(e["text"], e["label"], e["start_char"], e["end_char"]) for e in d["entities"]])
        if pipeline in (PIPE_FULL, PIPE_SYNTAX, PIPE_TAG_ONLY):
            print(f"{'TOKEN':<18} {'LEMMA':<18} {'POS':<7} {'TAG':<6} {'DEP':<12} {'HEAD':<5} {'IOB'}")
            for t in d["tokens"]:
                print(
                    f"{t['text']:<18} {t.get('lemma',''):<18} {t.get('pos',''):<7} "
                    f"{t.get('tag',''):<6} {t.get('dep',''):<12} {t.get('head',''):<5} {t.get('ent_iob','')}"
                )


if __name__ == "__main__":
    _main()
