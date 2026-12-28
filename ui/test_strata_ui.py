"""Unit & HTTP integration tests for the zero-dependency Strata-Metal UI."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

UI_DIR = pathlib.Path(__file__).resolve().parent
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

import strata_ui  # noqa: E402


class StrataUiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_no_update = os.environ.get("STRATA_UI_NO_UPDATE_CHECK")
        os.environ["STRATA_UI_NO_UPDATE_CHECK"] = "1"

    def tearDown(self) -> None:
        if self._prev_no_update is None:
            os.environ.pop("STRATA_UI_NO_UPDATE_CHECK", None)
        else:
            os.environ["STRATA_UI_NO_UPDATE_CHECK"] = self._prev_no_update

    def test_compare_release_tags(self) -> None:
        self.assertEqual(strata_ui.compare_release_tags("v0.3.20-metal.1", "v0.3.13-metal.1"), 1)
        self.assertEqual(strata_ui.compare_release_tags("v0.3.13-metal.1", "v0.3.20-metal.1"), -1)
        self.assertEqual(strata_ui.compare_release_tags("v0.3.20-metal.1", "v0.3.20-metal.1"), 0)
        self.assertEqual(strata_ui.compare_release_tags("v0.3.10-metal.2", "v0.3.10-metal.1"), 1)

    def test_sample_process_tree_memory_current_pid(self) -> None:
        self.assertGreater(strata_ui.sample_process_tree_memory(os.getpid()), 0)

    def test_discover_assets_bundle_fallback_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            data_dir = root / "data"
            bundle_dir = root / "bundle"
            (bundle_dir / "bin").mkdir(parents=True)
            bundled_muse = bundle_dir / "bin" / "strata-muse"
            bundled_muse.write_text("#!/bin/sh\n")
            os.chmod(bundled_muse, 0o755)
            (bundle_dir / "VERSION.txt").write_text("version=v0.3.20-metal.1\n")

            assets = strata_ui.discover_assets(data_dir, bundle_dir=bundle_dir)
            self.assertEqual(assets["installed_tag"], "v0.3.20-metal.1")
            self.assertEqual(pathlib.Path(assets["muse"]["binary"]["path"]), bundled_muse)

            # Once updated into writable data_dir/bin, data_dir overrides bundle_dir
            (data_dir / "bin").mkdir(parents=True)
            updated_muse = data_dir / "bin" / "strata-muse"
            updated_muse.write_text("#!/bin/sh\n")
            os.chmod(updated_muse, 0o755)
            (data_dir / "bin" / ".strata-release").write_text("v0.3.21-metal.1\n")

            assets2 = strata_ui.discover_assets(data_dir, bundle_dir=bundle_dir)
            self.assertEqual(assets2["installed_tag"], "v0.3.21-metal.1")
            self.assertEqual(pathlib.Path(assets2["muse"]["binary"]["path"]), updated_muse)

    def test_update_apply_preserves_models_and_verifies_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            data_dir = root / "data"
            (data_dir / "models").mkdir(parents=True)
            (data_dir / ".venv").mkdir(parents=True)
            keep_model = data_dir / "models" / "keep.gguf"
            keep_venv = data_dir / ".venv" / "keep"
            keep_model.write_bytes(b"MODEL_DATA")
            keep_venv.write_bytes(b"VENV_DATA")

            tag = "v0.3.99-metal.1"
            pkg = f"strata-metal-{tag}-macos-arm64-metal4"
            tar_path = root / f"{pkg}.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                for rel, content, mode in (
                    (f"{pkg}/bin/strata-muse", b"#!/bin/sh\necho new\n", 0o755),
                    (f"{pkg}/ui/strata_ui.py", b"# updated\n", 0o644),
                    (f"{pkg}/VERSION.txt", f"version={tag}\n".encode("utf-8"), 0o644),
                ):
                    info = tarfile.TarInfo(rel)
                    info.size = len(content)
                    info.mode = mode
                    tf.addfile(info, io.BytesIO(content))

            good_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
            sha_path = root / f"{pkg}.sha256"
            sha_path.write_text(f"{good_sha}  {pkg}.tar.gz\n", encoding="utf-8")

            stopped = []
            updated = []
            mgr = strata_ui.UpdateManager(data_dir)
            snap = mgr.apply(
                installed_tag="v0.3.20-metal.1",
                stop_engine_fn=lambda: stopped.append(True),
                on_updated_fn=lambda: updated.append(True),
                target_tag=tag,
                tar_url=tar_path.as_uri(),
                sha_url=sha_path.as_uri(),
                background=False,
            )
            self.assertEqual(snap["stage"], "done")
            self.assertTrue(snap["restart_required"])
            self.assertEqual(stopped, [True])
            self.assertEqual(updated, [True])
            self.assertEqual(keep_model.read_bytes(), b"MODEL_DATA")
            self.assertEqual(keep_venv.read_bytes(), b"VENV_DATA")
            self.assertEqual((data_dir / "bin" / ".strata-release").read_text().strip(), tag)
            self.assertTrue((data_dir / "bin" / "strata-muse").is_file())
            self.assertTrue((data_dir / "ui" / "strata_ui.py").is_file())

            # Bad checksum must be rejected cleanly
            bad_sha_path = root / "bad.sha256"
            bad_sha_path.write_text(f"{'0' * 64}  {pkg}.tar.gz\n", encoding="utf-8")
            bad_snap = mgr.apply(
                installed_tag=tag,
                stop_engine_fn=lambda: None,
                on_updated_fn=lambda: None,
                target_tag="v0.4.0-metal.1",
                tar_url=tar_path.as_uri(),
                sha_url=bad_sha_path.as_uri(),
                background=False,
            )
            self.assertEqual(bad_snap["stage"], "error")
            self.assertIn("SHA-256", bad_snap["error"])

    def test_update_check_and_concurrent_snapshot_no_deadlock(self) -> None:
        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"tag_name": "v9.9.9-metal.1", "html_url": "https://example.invalid"}).encode("utf-8")

        with tempfile.TemporaryDirectory() as td:
            ctrl = strata_ui.EngineController(strata_dir=pathlib.Path(td), api_port_override=18081)
            done = threading.Event()
            errors: list[BaseException] = []

            def _check_worker() -> None:
                try:
                    with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
                        snap = ctrl.check_updates()
                    self.assertTrue(snap["update"]["available"])
                    self.assertEqual(snap["update"]["latest_tag"], "v9.9.9-metal.1")
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                finally:
                    done.set()

            def _snap_worker() -> None:
                try:
                    for _ in range(25):
                        s = ctrl.snapshot()
                        self.assertIn("update", s)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            try:
                t1 = threading.Thread(target=_check_worker)
                t2 = threading.Thread(target=_snap_worker)
                t1.start()
                t2.start()
                t1.join(timeout=3.0)
                t2.join(timeout=3.0)
                self.assertTrue(done.is_set(), "check_updates deadlocked!")
                self.assertFalse(t1.is_alive(), "check_updates thread hung!")
                self.assertFalse(t2.is_alive(), "snapshot thread hung!")
                self.assertEqual(errors, [])
            finally:
                ctrl.shutdown()

    def test_qwen4_launch_resolves_bundle_terminal_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            data_dir = root / "data"
            bundle_dir = root / "bundle"
            (bundle_dir / "bin").mkdir(parents=True)
            b_strata = bundle_dir / "bin" / "strata"
            b_strata.write_text("#!/bin/sh\n")
            os.chmod(b_strata, 0o755)
            srv_py = bundle_dir / "terminal" / "serve" / "server.py"
            srv_py.parent.mkdir(parents=True)
            srv_py.write_text("# stub\n")

            # Incomplete terminal dir (missing strata_control) must not be selected over a complete fallback
            fallback = root / "incomplete"
            (fallback / "terminal" / "serve").mkdir(parents=True)
            (fallback / "terminal" / "serve" / "server.py").write_text("# stub\n")
            (bundle_dir / "terminal" / "strata_control").mkdir(parents=True)
            self.assertEqual(
                strata_ui._resolve_terminal_dir(fallback, bundle_dir=bundle_dir),
                bundle_dir / "terminal",
            )

            venv_py = data_dir / ".venv" / "bin" / "python"
            venv_py.parent.mkdir(parents=True)
            venv_py.write_text("#!/bin/sh\n")
            os.chmod(venv_py, 0o755)
            q4_cfg_dir = data_dir / "models" / "qwen4-gsq-iq3xxs" / "configs"
            q4_cfg_dir.mkdir(parents=True)
            (q4_cfg_dir / "config-t1.json").write_text(json.dumps({"args": [], "env": {}}))

            settings = strata_ui.sanitize_settings({})
            assets = strata_ui.discover_assets(data_dir, settings, bundle_dir=bundle_dir)
            _cmd, env = strata_ui.build_launch_command(
                "qwen4-t1", data_dir, settings, assets, runtime_cfg_dir=root, bundle_dir=bundle_dir
            )
            self.assertEqual(env["PYTHONPATH"], str(bundle_dir / "terminal"))

    def test_parse_muse_req_log_line(self) -> None:
        line = "strata-muse: req #12 stream=1 prompt=157 (cached=100) gen=160 tools=0 finish=length effort=xhigh pref=79.2t/s dec=29.4t/s"
        rec = strata_ui.parse_muse_req_log_line(line, ts=1000.0)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["id"], "muse-12")
        self.assertEqual(rec["prompt_tokens"], 157)
        self.assertEqual(rec["cached_tokens"], 100)
        self.assertEqual(rec["output_tokens"], 160)
        self.assertEqual(rec["prefill_tok_s"], 79.2)
        self.assertEqual(rec["decode_tok_s"], 29.4)
        self.assertEqual(rec["finish"], "length")

        aborted = "strata-muse: req #13 stream=1 prompt=50 (cached=0) gen=5 aborted=1 effort=high pref=40.0t/s dec=20.0t/s"
        rec2 = strata_ui.parse_muse_req_log_line(aborted, ts=1001.0)
        self.assertIsNotNone(rec2)
        self.assertEqual(rec2["finish"], "aborted")
        self.assertIsNone(strata_ui.parse_muse_req_log_line("unrelated log line"))

    def test_build_chat_payload_multiturn_controls_and_image(self) -> None:
        payload = strata_ui.build_chat_payload(
            {
                "system_prompt": "Be concise.",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
                    {"role": "assistant", "content": "Seen."},
                    {"role": "user", "content": "Explain."},
                ],
                "max_tokens": 1024,
                "temperature": 0.0,
                "thinking": "off",
            }
        )
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(len(payload["messages"]), 4)
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertFalse(payload["enable_thinking"])
        self.assertEqual(payload["reasoning_effort"], "none")

        payload2 = strata_ui.build_chat_payload({"prompt": "hi", "temperature": None, "thinking": "high"})
        self.assertNotIn("temperature", payload2)
        self.assertTrue(payload2["enable_thinking"])
        self.assertEqual(payload2["reasoning_effort"], "high")

    def test_requests_merge_and_clear_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = strata_ui.EngineController(strata_dir=pathlib.Path(td), api_port_override=18082)
            try:
                ctrl._merge_qwen4_requests(
                    {
                        "requests": [
                            {
                                "id": "r1",
                                "prompt_total": 1200,
                                "prompt_read": 200,
                                "prompt_ms": 1000.0,
                                "output_tokens": 80,
                                "decode_tok_s": 130.5,
                                "cached_tokens": 1000,
                            }
                        ]
                    }
                )
                snap = ctrl.snapshot()
                self.assertEqual(len(snap["requests"]), 1)
                self.assertEqual(snap["requests"][0]["id"], "qwen4-r1")
                self.assertEqual(snap["requests"][0]["prefill_tok_s"], 200.0)

                cleared = ctrl.clear_requests()
                self.assertEqual(cleared["requests"], [])
            finally:
                ctrl.shutdown()

    def test_requests_deduplicates_ui_and_engine_both_orders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = strata_ui.EngineController(strata_dir=pathlib.Path(td), api_port_override=18083)
            try:
                # Order 1: UI arrives first, engine poll arrives 1s later
                ctrl.record_request({
                    "id": "ui-1", "ts": 100.0, "engine": "qwen4-t1", "source": "ui",
                    "prompt_tokens": 63, "cached_tokens": 19, "output_tokens": 364,
                    "ttft_s": 0.35, "prefill_tok_s": 141.2, "decode_tok_s": 70.2, "finish": "stop",
                })
                ctrl.record_request({
                    "id": "qwen4-101", "ts": 101.0, "engine": "qwen4", "source": "engine",
                    "prompt_tokens": 63, "cached_tokens": 0, "output_tokens": 364,
                    "ttft_s": None, "prefill_tok_s": 141.2, "decode_tok_s": 70.2, "finish": "stop",
                })
                ctrl.record_request({
                    "id": "qwen4-101", "ts": 102.0, "engine": "qwen4", "source": "engine",
                    "prompt_tokens": 63, "cached_tokens": 0, "output_tokens": 364,
                    "ttft_s": None, "prefill_tok_s": 141.2, "decode_tok_s": 70.2, "finish": "stop",
                })
                reqs = ctrl.snapshot()["requests"]
                self.assertEqual(len(reqs), 1)
                self.assertEqual(reqs[0]["source"], "ui")
                self.assertEqual(reqs[0]["cached_tokens"], 19)
                self.assertEqual(reqs[0]["ttft_s"], 0.35)

                # Order 2: engine log arrives first, UI completes 0.5s later
                ctrl.record_request({
                    "id": "muse-5", "ts": 200.0, "engine": "muse", "source": "engine",
                    "prompt_tokens": 50, "cached_tokens": 32, "output_tokens": 80,
                    "ttft_s": None, "prefill_tok_s": 120.0, "decode_tok_s": 42.0, "finish": "stop",
                })
                ctrl.record_request({
                    "id": "ui-2", "ts": 200.5, "engine": "muse", "source": "ui",
                    "prompt_tokens": 50, "cached_tokens": 0, "output_tokens": 80,
                    "ttft_s": 0.41, "prefill_tok_s": 0.0, "decode_tok_s": 0.0, "finish": "stop",
                })
                ctrl.record_request({
                    "id": "muse-5", "ts": 201.0, "engine": "muse", "source": "engine",
                    "prompt_tokens": 50, "cached_tokens": 32, "output_tokens": 80,
                    "ttft_s": None, "prefill_tok_s": 120.0, "decode_tok_s": 42.0, "finish": "stop",
                })
                # Distinct external engine request (>5s later) must still be recorded
                ctrl.record_request({
                    "id": "muse-6", "ts": 210.0, "engine": "muse", "source": "engine",
                    "prompt_tokens": 50, "cached_tokens": 32, "output_tokens": 80,
                    "ttft_s": None, "prefill_tok_s": 118.0, "decode_tok_s": 41.0, "finish": "stop",
                })
                reqs = ctrl.snapshot()["requests"]
                self.assertEqual(len(reqs), 3)
                by_id = {r["id"]: r for r in reqs}
                self.assertEqual(by_id["ui-2"]["ttft_s"], 0.41)
                self.assertEqual(by_id["ui-2"]["cached_tokens"], 32)
                self.assertEqual(by_id["ui-2"]["decode_tok_s"], 42.0)
                self.assertEqual(by_id["muse-6"]["source"], "engine")
            finally:
                ctrl.shutdown()

    def test_parse_vm_stat_and_swap(self) -> None:
        vm_out = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                               10000.\n"
            "Pages inactive:                           20000.\n"
            "Pages speculative:                         5000.\n"
            "Pages occupied by compressor:             12000.\n"
        )
        swap_out = "total = 2048.00M  used = 512.50M  free = 1535.50M  (encrypted)\n"
        swap_bytes = strata_ui.parse_swapusage(swap_out)
        self.assertEqual(swap_bytes, int(512.5 * 1024 * 1024))

        total = 24 * 1024**3
        mem = strata_ui.parse_vm_stat(vm_out, total, swap_bytes)
        self.assertEqual(mem["available_bytes"], 35000 * 16384)
        self.assertEqual(mem["compressed_bytes"], 12000 * 16384)
        self.assertEqual(mem["used_bytes"], total - 35000 * 16384)
        self.assertEqual(mem["swap_used_bytes"], swap_bytes)
        self.assertGreater(mem["pressure_pct"], 90.0)

    def test_parse_ps_tree_rss(self) -> None:
        ps = (
            "  100     1   1024\n"
            "  101   100   2048\n"
            "  102   101   4096\n"
            "  200     1   9999\n"
        )
        self.assertEqual(strata_ui.parse_ps_tree_rss(ps, 100), (1024 + 2048 + 4096) * 1024)
        self.assertEqual(strata_ui.parse_ps_tree_rss(ps, 999), 0)

    def test_normalize_metrics_muse_nemochonk_qwen4(self) -> None:
        muse_raw = {
            "engine": {"name": "strata-muse", "max_context": 131072, "busy": True},
            "live": {
                "tok_s": 43.1,
                "prefill_tok_s_mean": 119.1,
                "prompt_tokens": 3989,
                "kv_used": 4050,
                "prefill_done": 2048,
                "prefill_total": 4096,
            },
            "totals": {"prompt_tokens": 4000, "prompt_ms": 33585.0, "output_tokens": 128, "decode_ms": 2970.0},
            "muse_profile": {
                "prefill_ms": 33585.0,
                "prefill_tokens": 4000,
                "verify_ms": 2000.0,
                "verify_steps": 32,
                "dflash_inject_ms": 200.0,
                "dflash_draft_ms": 300.0,
                "spec_rounds": 32,
                "spec_drafted": 224,
                "spec_accepted": 96,
            },
        }
        m = strata_ui.normalize_metrics(muse_raw)
        self.assertEqual(m["engine_name"], "strata-muse")
        self.assertTrue(m["busy"])
        self.assertEqual(m["decode_tok_s"], 43.1)
        self.assertEqual(m["prefill_tok_s"], 119.1)
        self.assertEqual(m["prefill_done"], 2048)
        self.assertEqual(m["prefill_total"], 4096)
        self.assertEqual(m["kv_used"], 4050)
        self.assertEqual(m["kv_max"], 131072)
        self.assertIsNotNone(m["dflash"])
        self.assertAlmostEqual(m["dflash"]["accept_pct"], 42.9, places=1)
        self.assertAlmostEqual(m["dflash"]["tok_per_step"], 4.0, places=2)

        nc_raw = {
            "engine": {"max_context": 131072},
            "live": {"tok_s": 22.8, "prefill_tok_s_mean": 284.8, "prompt_tokens": 108949},
            "totals": {"prompt_tokens": 108949, "prompt_ms": 382500.0, "output_tokens": 200, "decode_ms": 8771.0},
        }
        nc = strata_ui.normalize_metrics(nc_raw)
        self.assertEqual(nc["decode_tok_s"], 22.8)
        self.assertEqual(nc["prefill_tok_s"], 284.8)
        self.assertEqual(nc["kv_used"], 108949)
        self.assertIsNone(nc["dflash"])

        q4_raw = {
            "engine": {"max_context": 524288},
            "live": {"tok_s": 0.0, "prefill_tok_s_mean": 0.0, "prompt_tokens": 0},
            "totals": {"output_tokens": 0, "decode_ms": 0.0, "prompt_tokens": 0, "prompt_ms": 0.0},
            "requests": [{"decode_tok_s": 135.3, "prompt_read": 4000, "prompt_ms": 10000.0, "prompt_total": 4096}],
            "conversation_cache": {"last_prompt": 4096},
        }
        q4 = strata_ui.normalize_metrics(q4_raw)
        self.assertEqual(q4["decode_tok_s"], 135.3)
        self.assertEqual(q4["prefill_tok_s"], 400.0)
        self.assertEqual(q4["kv_used"], 4096)
        self.assertEqual(q4["kv_max"], 524288)

    def test_discover_assets_prioritizes_ista_gsq_rco(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "bin").mkdir()
            muse_bin = root / "bin" / "strata-muse"
            muse_bin.write_text("#!/bin/sh\n")
            os.chmod(muse_bin, 0o755)

            unsloth_dir = root / "models" / "muse-unsloth"
            ista_dir = root / "models" / "muse-glimmer-1.5-30b-gsq-rco"
            unsloth_dir.mkdir(parents=True)
            ista_dir.mkdir(parents=True)

            (unsloth_dir / "Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf").write_bytes(b"u")
            ista_model = ista_dir / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
            ista_draft = ista_dir / "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
            ista_model.write_bytes(b"i")
            ista_draft.write_bytes(b"d")

            assets = strata_ui.discover_assets(root)
            self.assertTrue(assets["muse"]["ready"])
            self.assertEqual(pathlib.Path(assets["muse"]["model"]["path"]).name, ista_model.name)
            self.assertEqual(pathlib.Path(assets["muse"]["draft"]["path"]).name, ista_draft.name)

    def test_nemochonk_discovery_prefers_ista_gsq_rco(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(pathlib.Path, "home", return_value=pathlib.Path(td)):
            root = pathlib.Path(td)
            (root / "bin").mkdir()
            nc_bin = root / "bin" / "strata-nemochonk"
            nc_bin.write_text("#!/bin/sh\n")
            os.chmod(nc_bin, 0o755)

            unsloth_dir = root / "models" / "nemochonk-unsloth"
            ista_dir = root / "models" / "nemochonk-nano-95b-gsq-rco-iq2xxs"
            unsloth_dir.mkdir(parents=True)
            ista_dir.mkdir(parents=True)

            (unsloth_dir / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf").write_bytes(b"u")
            ista_model = ista_dir / "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf"
            ista_model.write_bytes(b"i")

            assets = strata_ui.discover_assets(root)
            self.assertTrue(assets["nemochonk"]["ready"])
            self.assertEqual(pathlib.Path(assets["nemochonk"]["model"]["path"]).name, ista_model.name)

    def test_build_launch_command_all_engines(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(pathlib.Path, "home", return_value=pathlib.Path(td)):
            root = pathlib.Path(td)
            (root / "bin").mkdir()
            for name in ("strata", "strata-muse", "strata-nemochonk"):
                p = root / "bin" / name
                p.write_text("#!/bin/sh\n")
                os.chmod(p, 0o755)
            venv_py = root / ".venv" / "bin" / "python"
            venv_py.parent.mkdir(parents=True)
            venv_py.write_text("#!/bin/sh\n")
            os.chmod(venv_py, 0o755)

            q4_cfg_dir = root / "models" / "qwen4-gsq-iq3xxs" / "configs"
            q4_cfg_dir.mkdir(parents=True)
            (q4_cfg_dir / "config-t1.json").write_text(json.dumps({"args": [], "env": {}}))

            nc_dir = root / "models" / "nc"
            nc_dir.mkdir(parents=True)
            (nc_dir / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf").write_bytes(b"n")
            (nc_dir / "nc_profile.bin").write_bytes(b"p")

            mu_dir = root / "models" / "mu"
            mu_dir.mkdir(parents=True)
            (mu_dir / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf").write_bytes(b"m")
            (mu_dir / "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf").write_bytes(b"d")

            settings = strata_ui.sanitize_settings({"api_port": 9091, "nemochonk": {"spec": True}})
            assets = strata_ui.discover_assets(root, settings)

            mu_cmd, _ = strata_ui.build_launch_command("muse", root, settings, assets, runtime_cfg_dir=root)
            self.assertIn("--draft", mu_cmd)
            self.assertIn("--spec", mu_cmd)
            self.assertIn("7", mu_cmd)
            self.assertIn("9091", mu_cmd)

            nc_cmd, _ = strata_ui.build_launch_command("nemochonk", root, settings, assets, runtime_cfg_dir=root)
            self.assertIn("--arena-gb", nc_cmd)
            self.assertIn("--spec", nc_cmd)
            self.assertIn("--expert-profile", nc_cmd)

            q4_cmd, q4_env = strata_ui.build_launch_command("qwen4-t1", root, settings, assets, runtime_cfg_dir=root)
            self.assertIn("serve.server", q4_cmd)
            self.assertTrue(q4_env["PYTHONPATH"].endswith("terminal"))
            overlay = json.loads((root / "strata-ui-config-t1.json").read_text())
            self.assertEqual(overlay["env"]["STRATA_METAL_ARENA_GB"], "12.7")
            self.assertEqual(overlay["env"]["STRATA_METAL_ZERO_CUT"], "1")

    def test_http_server_endpoints_and_static_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ctrl = strata_ui.EngineController(strata_dir=root, api_port_override=18080)
            srv = strata_ui.create_server("127.0.0.1", 0, ctrl)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn(b"Strata-Metal", resp.read())

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as resp:
                    data = json.loads(resp.read())
                    self.assertEqual(data["api_port"], 18080)
                    self.assertIn("muse", data["assets"])

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/static/style.css", timeout=2) as resp:
                    self.assertEqual(resp.status, 200)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/static/../strata_ui.py", timeout=2)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                srv.shutdown()
                srv.server_close()
                ctrl.shutdown()


if __name__ == "__main__":
    unittest.main()
