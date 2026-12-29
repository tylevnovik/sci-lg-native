"""Native regression suite. Build and export first. Use --require-cuda to disallow skips."""
from __future__ import annotations

import argparse
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from spacy.lang.en.lemmatizer import EnglishLemmatizer
from spacy.lookups import Lookups
from spacy.tokens import Doc
from spacy.vocab import Vocab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import sci_lg_native as sl
from verify_tokenizers import TokenSpan

DATA = ROOT / "data"
CLI = ROOT / "build" / "sci_lg.exe"
RAW = DATA / "sci_lg_vectors.bin"
SLIM = DATA / "sci_lg_vectors_proj_i8.bin"
REQUIRE_CUDA = False
EXAMPLES = ["These bases were acidic.", "", "X", "The temperature was 300 K.", "İ ΟΣ ΣΩΣ β", "   "]


def cli(*args: str, ok: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [str(CLI), "--threads", "4", *args],
        cwd=ROOT, capture_output=True, timeout=90, encoding="utf-8",
    )
    if ok and result.returncode:
        raise AssertionError(result.stderr)
    if not ok and not result.returncode:
        raise AssertionError("An unsupported invocation silently succeeded")
    return result


def check_same(expected: dict, actual: dict) -> None:
    """Check every byte, including low bits of returned 96-wide vectors."""
    if expected.keys() != actual.keys():
        raise AssertionError("Output schemas differ")
    for name, values in expected.items():
        other = actual[name]
        if values.dtype != other.dtype or values.shape != other.shape:
            raise AssertionError(f"Output layout mismatch for {name}")
        np.testing.assert_array_equal(values.view(np.uint8), other.view(np.uint8), err_msg=name)


def synthetic(lengths: list[int]) -> tuple:
    """Include zero-length docs, OOV rows and varying SPACY and IS_SPACE features."""
    rng = np.random.default_rng(192)
    n = sum(lengths)
    offsets = np.cumsum([0, *lengths], dtype=np.uint32)
    feat = rng.integers(0, 1 << 63, size=(n, 6), dtype=np.uint64)
    feat[:, 4:] &= 1
    row_ids = rng.integers(0, 600000, size=n, dtype=np.int32)
    row_ids[::5] = -1
    row_ids[1::17] = -2  # also OOV, never a pad
    return offsets, feat, feat[:, 0], feat[:, 1], row_ids, None


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = sl.SciLgNativeEngine(vectors_path=RAW, enable_gpu=True, n_threads=4)
        cls.addClassCleanup(cls.engine.close)
        if REQUIRE_CUDA and not cls.engine.has_cuda:
            raise AssertionError("Expected CUDA. " + cls.engine.last_error)

    def test_arena_growth(self):
        # Force growth beyond the 8 MiB per-thread arena with live tensors,
        # then reuse it. The reference run has a pre-grown arena.
        sample = synthetic([2019])
        for backend in (sl.BACKEND_CPU_FP32, sl.BACKEND_CPU_INT8_ALL):
            with sl.SciLgNativeEngine(n_threads=1, enable_gpu=False, vectors_path=RAW) as eng:
                first, _ = eng.run_arrays(*sample, backend=backend, pipeline=sl.PIPE_FULL)
                second, _ = eng.run_arrays(*sample, backend=backend, pipeline=sl.PIPE_FULL)
                check_same(first, second)

    def test_tag_only(self):
        sample = synthetic([0, 1, 7, 0, 63, 64, 65, 41, 0])
        for be in (sl.BACKEND_CPU_FP32, sl.BACKEND_CPU_INT8_ALL, sl.BACKEND_CPU_INT8_MIXED):
            tag, _ = self.engine.run_arrays(*sample, backend=be, pipeline=sl.PIPE_TAG_ONLY)
            parsed, _ = self.engine.run_arrays(*sample, backend=be, pipeline=sl.PIPE_SYNTAX)
            for key in ("tag_ids", "pos_ids", "morph_ids", "lemma_hashes"):
                np.testing.assert_array_equal(tag[key], parsed[key])
            for key in ("heads", "dep_ids", "sent_starts", "ent_iob"):
                self.assertFalse(np.any(tag[key]), key)
        output = cli("--no-gpu", "--pipe", "tag_only", "--format", "json", EXAMPLES[0])
        token = json.loads(output.stdout)[0]["tokens"][1]
        self.assertEqual(set(token), {"text", "tag", "pos", "morph", "lemma"})
        self.assertEqual(token["lemma"], "basis")

    def test_all_exception_forms(self):
        # Compare against the source model, not the exported list of winners.
        folder = sl._resolve_model_dir(None) / "lemmatizer" / "lookups"
        vocab = Vocab()
        reference = EnglishLemmatizer(vocab, model=None, mode="rule")
        reference.lookups = Lookups().from_disk(folder)
        table = reference.lookups.get_table("lemma_exc")
        mid = self.engine.morph_labels.index("")
        count = changed = 0
        for pos in ("adj", "adv", "noun", "verb", "punct"):
            entries = table.get(pos, {})
            pid = self.engine.pos_labels.index(pos.upper())
            for t in Doc(vocab, words=sorted(entries)):
                t.pos_ = pos.upper()
                expected = reference.rule_lemmatize(t)[0]
                self.assertEqual(self.engine.lemmatize(t.text, pid, mid), expected, (pos, t.text))
                changed += expected != entries[t.text][0]
                count += 1
        self.assertEqual((count, changed), (5965, 72))

    def test_attribute_lemmas_in_c_api(self):
        # Call the same C function that a non-Python client uses. The Python
        # wrapper also knows these strings and could conceal an empty result.
        known = self.engine._ar_lemma_hash_to_str
        self.assertTrue(known)
        lookup = self.engine.lib.sci_lg_lemmatize_token
        for key, expected in known.items():
            raw = expected.encode("utf-8")
            buf = c.create_string_buffer(len(raw) + 1)
            n = lookup(self.engine.handle, b"", 0, 0, key, buf, len(buf))
            self.assertEqual((n, buf.value), (len(raw), raw))

    def test_lowercase_and_offsets(self):
        # The lower form may have more code points than the original.
        examples = ["İ", "İSTANBUL", "Σ", "ΟΣ", "ΣΟΣ", "AΣB", "Ο\u0301Σ", "AΣ\u0301B", "AΣ\u0301"]
        for text in examples:
            self.assertEqual(self.engine.lemmatize(text, 0, 0), text.lower())
        tok = self.engine.lib.sci_lg_tokenize_batch
        tok.argtypes = [c.c_void_p, c.c_int32, c.c_int32, c.c_int32, c.POINTER(c.c_char_p),
                        c.POINTER(c.c_uint32), c.POINTER(c.c_uint32), c.POINTER(TokenSpan),
                        c.c_int32, c.POINTER(c.c_int32)]
        raw = [s.encode() for s in examples]
        strings = (c.c_char_p * len(raw))(*raw)
        hashes = Vocab().strings
        for mode in (0, 1):
            offsets = (c.c_uint32 * (len(raw) + 1))()
            tokens = (TokenSpan * (4 * len(raw)))()
            count = c.c_int32()
            rc = tok(self.engine.handle, mode, 1, len(raw), strings, None, offsets, tokens,
                     len(tokens), c.byref(count))
            self.assertEqual(rc, 0)
            for i, s in enumerate(raw):
                spans = tokens[offsets[i]:offsets[i + 1]]
                self.assertEqual(b"".join(s[t.byte_start:t.byte_end] for t in spans), s)
                for t in spans:
                    text = s[t.byte_start:t.byte_end].decode()
                    self.assertEqual(t.lower_h, hashes[text.lower()], (text, mode))

    def test_reject_bad_inputs(self):
        cli("--backend", "cuda_fp32", "--no-gpu", "x", ok=False)
        cli("--backend", "cuda_fp32", "--exact", "x", ok=False)
        bad = list(synthetic([2, 4]))
        bad[1] = bad[1][:-1]
        with self.assertRaises(ValueError):
            self.engine.run_arrays(*bad)
        sample = synthetic([2, 4])
        for offsets in ([0, 2.1, 6], [0, 2**32 + 2, 6], [0, -1, 6], [1, 2, 6], [], 0):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                self.engine.run_arrays(offsets, *sample[1:])
        matrix, _ = self.engine.run_arrays(*sample)
        flat, _ = self.engine.run_arrays(sample[0], sample[1].ravel(), *sample[2:])
        check_same(matrix, flat)
        with sl.SciLgNativeEngine(n_threads=1, enable_gpu=False) as cpu:
            self.assertFalse(cpu.has_cuda)
            with self.assertRaises(RuntimeError):
                cpu.run_arrays(*synthetic([3]), backend=sl.BACKEND_CUDA_FP32)

    def test_cuda_against_cpu(self):
        if not self.engine.has_cuda:
            self.skipTest("No CUDA companion or device")
        small = synthetic([0, 1, 2, 0, 3, 4, 47, 63, 64, 65, 127, 128, 129, 0])
        for vec in (RAW, SLIM):
            with self.subTest(vectors=vec.name), sl.SciLgNativeEngine(vectors_path=vec) as eng:
                self.assertTrue(eng.has_cuda, eng.last_error)
                for pipeline in (sl.PIPE_TAG_ONLY, sl.PIPE_FULL, sl.PIPE_SYNTAX, sl.PIPE_NER_ONLY):
                    opts = dict(pipeline=pipeline, return_tokvecs=True)
                    ref, _ = eng.run_arrays(*small, backend=sl.BACKEND_CPU_FP32, **opts)
                    got, _ = eng.run_arrays(*small, backend=sl.BACKEND_CUDA_FP32, **opts)
                    check_same(ref, got)
                # No tensor copy requested. The tagger must still return all four columns.
                ref, _ = eng.run_arrays(*small, pipeline=sl.PIPE_TAG_ONLY)
                got, _ = eng.run_arrays(*small, pipeline=sl.PIPE_TAG_ONLY, backend=sl.BACKEND_CUDA_FP32)
                check_same(ref, got)
        # Allocations belong to their engine. Destruction of one cannot affect another.
        again, _ = self.engine.run_arrays(*small, pipeline=sl.PIPE_TAG_ONLY, backend=sl.BACKEND_CUDA_FP32)
        cpu, _ = self.engine.run_arrays(*small, pipeline=sl.PIPE_TAG_ONLY)
        check_same(cpu, again)

    def test_cuda_long_document_and_neighbours(self):
        if not self.engine.has_cuda:
            self.skipTest("No CUDA companion or device")
        # One document crosses a tile boundary, followed by an empty document
        # and short neighbours. Copy vectors as well as the winning tag IDs.
        sample = synthetic([1, 0, 65545, 0, 2, 8, 0])
        opts = dict(pipeline=sl.PIPE_TAG_ONLY, return_tokvecs=True)
        ref, _ = self.engine.run_arrays(*sample, **opts)
        got, _ = self.engine.run_arrays(*sample, backend=sl.BACKEND_CUDA_FP32, **opts)
        check_same(ref, got)
        last = tuple([np.array([0, 8], dtype=np.uint32)] + [a[-8:] if a is not None else a for a in sample[1:]])
        single, _ = self.engine.run_arrays(*last, backend=sl.BACKEND_CUDA_FP32, **opts)
        check_same({name: v[-8:] for name, v in ref.items()}, single)

    def test_cuda_cli(self):
        if not self.engine.has_cuda:
            self.skipTest("No CUDA companion or device")
        for mode in ("fast", "pcre2"):
            args = ["--format", "jsonl", "--pipe", "tag_only", "--tokenizer", mode, "--keep-empty"]
            for text in EXAMPLES:
                args.extend(["--text", text])
            cpu = cli("--backend", "cpu_fp32", "--batch-size", "1", *args).stdout
            gpu = cli("--backend", "cuda_fp32", "--batch-size", "5", *args).stdout
            self.assertEqual(cpu, gpu)
            self.assertEqual([json.loads(line)["text"] for line in gpu.splitlines()], EXAMPLES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    args, rest = parser.parse_known_args()
    REQUIRE_CUDA = args.require_cuda
    unittest.main(argv=[sys.argv[0], *rest])
