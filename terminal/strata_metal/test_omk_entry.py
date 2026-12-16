"""Unit tests for the strata_metal OMK entry point and wheel version normalization."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from strata_metal import __main__ as omk_entry

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import package_wheel  # noqa: E402


class TestOmkEntry(unittest.TestCase):
    def test_build_config_readonly_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            tok_dir = model_dir / "pack" / "tokenizer"
            tok_dir.mkdir(parents=True)
            cache_dir = root / "cache"

            for fname in (
                "trunk40.gguf",
                "trunk40.gguf.experts",
                "Qwen4-35B-A3B-PLE-Q4.gguf",
                "dflash2-q4_0-sel4.pack",
                "expert-profile-en-code-ru.bin",
                "draft_vocab_en_code_ru_85k.bin",
            ):
                (model_dir / fname).write_bytes(b"stub")
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")

            fake_strata = root / "strata"
            fake_strata.write_bytes(b"#!/bin/sh\nexit 0\n")
            fake_strata.chmod(0o644)

            # Seal model_dir and subdirs read-only (as OMK store does)
            for p in (tok_dir, model_dir / "pack", model_dir):
                os.chmod(p, 0o555)
            try:
                parser = omk_entry.build_parser()
                args = parser.parse_args(
                    [
                        "--weights", str(model_dir / "trunk40.gguf"),
                        "--draft", str(model_dir / "dflash2-q4_0-sel4.pack"),
                        "--context", "131072",
                        "--port", "18095",
                        "--cache-dir", str(cache_dir),
                        "--strata-bin", str(fake_strata),
                    ]
                )
                cfg = omk_entry.build_config(args)
            finally:
                for p in (model_dir, model_dir / "pack", tok_dir):
                    os.chmod(p, 0o755)

            self.assertEqual(cfg["exe"], str(fake_strata.resolve()))
            self.assertEqual(cfg["cwd"], str(cache_dir.resolve()))
            self.assertEqual(cfg["tokenizer"], str(tok_dir.resolve()))
            self.assertEqual(cfg["host"], "127.0.0.1")
            self.assertEqual(cfg["port"], 18095)
            self.assertEqual(cfg["backend"], "metal")
            self.assertEqual(cfg["drafting"], "dflash2")
            self.assertTrue(Path(cfg["log"]).parent.is_dir())
            self.assertEqual(stat.S_IMODE(fake_strata.stat().st_mode) & 0o111, 0o111)

            # Check flags in engine_args
            ea = cfg["args"]
            self.assertIn("--native", ea)
            self.assertIn(str((model_dir / "trunk40.gguf").resolve()), ea)
            self.assertIn("--ple-gguf", ea)
            self.assertIn(str((model_dir / "Qwen4-35B-A3B-PLE-Q4.gguf").resolve()), ea)
            self.assertIn("--draft-model", ea)
            self.assertIn(str((model_dir / "dflash2-q4_0-sel4.pack").resolve()), ea)
            self.assertIn("--mtp-draft-vocab", ea)
            self.assertIn("--max-context", ea)
            self.assertIn("131072", ea)
            self.assertNotIn("--conversation-spill-dir", ea)

            # Check default T=1 lossless env mapping
            env = cfg["env"]
            self.assertEqual(env["STRATA_METAL_ARENA_GB"], "12.7")
            self.assertEqual(env["STRATA_METAL_SEG_FILL"], "off")
            self.assertEqual(env["STRATA_METAL_F16"], "1")
            self.assertEqual(env["STRATA_METAL_HC_MMA"], "2")
            self.assertEqual(env["STRATA_METAL_DENSE_MMA"], "1")
            self.assertEqual(env["STRATA_METAL_MOE_F16"], "1")
            self.assertEqual(env["STRATA_METAL_KV_K4"], "1")
            self.assertEqual(env["STRATA_METAL_IDX_FP16"], "1")
            self.assertNotIn("STRATA_METAL_KV_SSD", env)

    def test_tuning_flag_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            (model_dir / "pack" / "tokenizer").mkdir(parents=True)
            (model_dir / "trunk40.gguf").write_bytes(b"stub")
            fake_strata = root / "strata"
            fake_strata.write_bytes(b"")

            parser = omk_entry.build_parser()
            args = parser.parse_args(
                [
                    "--weights", str(model_dir / "trunk40.gguf"),
                    "--cache-dir", str(root / "cache"),
                    "--strata-bin", str(fake_strata),
                    "--arena-gb", "9.5",
                    "--seg-fill", "cut",
                    "--no-f16",
                    "--hc-mma", "1",
                    "--dense-mma", "0",
                    "--no-moe-f16",
                    "--kv-ssd",
                    "--kv-hot-k", "32",
                    "--no-kv-hot-nocut",
                    "--spill-mib", "4096",
                ]
            )
            cfg = omk_entry.build_config(args)
            env = cfg["env"]
            self.assertEqual(env["STRATA_METAL_ARENA_GB"], "9.5")
            self.assertEqual(env["STRATA_METAL_SEG_FILL"], "cut")
            self.assertEqual(env["STRATA_METAL_F16"], "0")
            self.assertEqual(env["STRATA_METAL_HC_MMA"], "1")
            self.assertEqual(env["STRATA_METAL_DENSE_MMA"], "0")
            self.assertEqual(env["STRATA_METAL_MOE_F16"], "0")
            self.assertEqual(env["STRATA_METAL_KV_SSD"], "1")
            self.assertEqual(env["STRATA_METAL_KV_HOT_K"], "32")
            self.assertEqual(env["STRATA_METAL_KV_HOT_NOCUT"], "0")
            self.assertIn("--conversation-spill-dir", cfg["args"])
            self.assertIn("4096", cfg["args"])

    def test_normalize_pep440(self) -> None:
        self.assertEqual(package_wheel.normalize_pep440("v0.2.32-metal.1"), "0.2.32.1")
        self.assertEqual(package_wheel.normalize_pep440("v0.2.31-metal.2"), "0.2.31.2")
        self.assertEqual(package_wheel.normalize_pep440("v0.2.31"), "0.2.31")
        self.assertEqual(package_wheel.normalize_pep440("0.2.31-rc.1"), "0.2.31rc1")
        with self.assertRaises(ValueError):
            package_wheel.normalize_pep440("bad-version-tag")


if __name__ == "__main__":
    unittest.main()
