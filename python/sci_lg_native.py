"""Thin Python ctypes wrapper for the native sci-lg-native C++/ROCm engine."""

from __future__ import annotations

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
if BUILD_DIR.exists():
    os.add_dll_directory(str(BUILD_DIR))

BACKEND_CPU_FP32 = 0
BACKEND_CPU_INT8_ALL = 1
BACKEND_CPU_INT8_MIXED = 2
BACKEND_GPU_FP32 = 3
BACKEND_GPU_FP16 = 4

PIPE_FULL = 0
PIPE_NER_ONLY = 1
PIPE_SYNTAX = 2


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


class SciLgNativeEngine:
    def __init__(
        self,
        model_bin: pathlib.Path | str = DATA_DIR / "sci_lg_native.bin",
        vectors_path: pathlib.Path | str = "",
        idx_path: pathlib.Path | str = DATA_DIR / "sci_lg_key2row.idx",
        n_threads: int = 8,
        enable_gpu: bool = True,
        tokenizer_model_dir: pathlib.Path | str | None = None,
    ) -> None:
        self.lib = c.CDLL(str(BUILD_DIR / "sci_lg_cpu.dll"))
        self.lib.sci_lg_create.argtypes = [c.c_char_p, c.c_char_p, c.c_char_p, c.c_int32, c.c_int32]
        self.lib.sci_lg_create.restype = c.c_void_p
        self.lib.sci_lg_destroy.argtypes = [c.c_void_p]
        self.lib.sci_lg_has_gpu.argtypes = [c.c_void_p]
        self.lib.sci_lg_has_gpu.restype = c.c_int32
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
            raise RuntimeError("Failed to initialize sci_lg_cpu.dll")

        # Load manifest for string label decoding
        raw = pathlib.Path(model_bin).read_bytes()
        jlen, _, _ = struct.unpack_from("<QQQ", raw, 8)
        self.manifest = json.loads(raw[64 : 64 + jlen].decode("utf-8"))
        self.tag_labels = self.manifest["tag_labels"]
        self.pos_labels = self.manifest["pos_labels"]
        self.morph_labels = self.manifest["morph_labels"]
        self.dep_labels = self.manifest["dep_labels"]

        self.nlp_tok = None
        if tokenizer_model_dir is not None:
            troot = pathlib.Path(tokenizer_model_dir)
            cfg = spacy.util.load_config(troot / "config.cfg")
            meta = spacy.util.get_model_meta(troot)
            self.nlp_tok = spacy.util.load_model_from_config(cfg, meta=meta)
            self.nlp_tok.select_pipes(enable=[])
            self.nlp_tok.tokenizer.from_disk(troot / "tokenizer")

    @property
    def has_gpu(self) -> bool:
        return bool(self.lib.sci_lg_has_gpu(self.handle))

    @property
    def last_error(self) -> str:
        return (self.lib.sci_lg_last_error(self.handle) or b"").decode("utf-8", errors="replace")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.sci_lg_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()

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
        n_docs = int(len(doc_offsets) - 1)
        total = int(doc_offsets[-1])
        doc_offsets = np.ascontiguousarray(doc_offsets, dtype=np.uint32)
        feats = np.ascontiguousarray(feats, dtype=np.uint64)
        orths = np.ascontiguousarray(orths, dtype=np.uint64)
        lowers = np.ascontiguousarray(lowers, dtype=np.uint64)
        if row_ids is not None:
            row_ids = np.ascontiguousarray(row_ids, dtype=np.int32)
        if is_space is not None:
            is_space = np.ascontiguousarray(is_space, dtype=np.uint8)

        tags = np.empty(total, dtype=np.int32)
        pos = np.empty(total, dtype=np.int32)
        morph = np.empty(total, dtype=np.int32)
        heads = np.empty(total, dtype=np.int32)
        deps = np.empty(total, dtype=np.int32)
        sents = np.empty(total, dtype=np.int8)
        iob = np.empty(total, dtype=np.uint8)
        lems = np.empty(total, dtype=np.uint64)
        tokvecs = np.empty((total, 96), dtype=np.float32) if return_tokvecs else None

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
        if self.nlp_tok is None:
            raise RuntimeError("Pass tokenizer_model_dir to use run_texts()")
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
        return self.run_arrays(
            offsets, feats, orths, lowers, None, is_space, backend=backend, pipeline=pipeline
        )
