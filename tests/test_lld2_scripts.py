"""Unit tests for LLD 02 scripts: run_finetune.sh, average_checkpoints.py, run_qat_export.sh, verify_tzf_export.py."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


class TestRunFinetuneAndQatExport(unittest.TestCase):
    def _has_real_prereqs(self) -> bool:
        return (
            (REPO_ROOT / "tinyasr_work/ner_init/model.safetensors").is_file()
            and (REPO_ROOT / "tinyasr_work/data/mix.json").is_file()
            and (REPO_ROOT / "tinyasr_work/data/manifests/valid_cuts.jsonl.gz").is_file()
            and (REPO_ROOT / "tinyasr_work/train/recipes/zipformer_tdt_ner.json").is_file()
        )

    def test_run_finetune_dry_run_passes(self) -> None:
        if not self._has_real_prereqs():
            self.skipTest("tinyasr_work prerequisites missing")
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts/run_finetune.sh"), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("Preflight OK", proc.stdout)
        self.assertIn("zipformer_v9a/train.py", proc.stdout)
        self.assertIn("--max-duration 600", proc.stdout)

    def test_run_finetune_rejects_nested_mix_json(self) -> None:
        if not self._has_real_prereqs():
            self.skipTest("tinyasr_work prerequisites missing")
        with tempfile.TemporaryDirectory() as tmp:
            bad_mix = Path(tmp) / "bad_mix.json"
            bad_mix.write_text(
                json.dumps({"train": [{"name": "synth", "cuts": "/tmp/a.jsonl.gz", "weight": 0.75}]}),
                encoding="utf-8",
            )
            env = dict(**__import__("os").environ, MIX_JSON=str(bad_mix))
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "scripts/run_finetune.sh"), "--dry-run"],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("PREFLIGHT ERROR", proc.stderr)
            self.assertIn("MIX_JSON", proc.stderr)

    def test_run_qat_export_dry_run_passes(self) -> None:
        if not self._has_real_prereqs():
            self.skipTest("tinyasr_work prerequisites missing")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dummy_avg = tmp_path / "averaged.safetensors"
            save_file({"dummy": torch.zeros(2)}, str(dummy_avg))
            out_tzf = tmp_path / "dist" / "model.tzf.gz"
            env = dict(
                **__import__("os").environ,
                INIT_CKPT=str(dummy_avg),
                QAT_DIR=str(tmp_path / "qat"),
                OUT_TZF=str(out_tzf),
            )
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "scripts/run_qat_export.sh"), "--dry-run"],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertIn("Preflight OK", proc.stdout)
            self.assertIn("--qat", proc.stdout)
            self.assertIn("export_tzf2.py", proc.stdout)
            self.assertIn("V5_TOK_SIZE=1048", proc.stdout)
            self.assertIn("all=4g64,join=8,dec=8,embed=8", proc.stdout)
            self.assertFalse(out_tzf.exists())


class TestAverageCheckpoints(unittest.TestCase):
    def test_average_safetensors_exact_math_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            c1 = tmp_path / "c1.safetensors"
            c2 = tmp_path / "c2.safetensors"
            out = tmp_path / "averaged.safetensors"
            save_file(
                {"w": torch.tensor([[1.0, 2.0], [3.0, 4.0]]), "buf": torch.tensor([1, 2], dtype=torch.int64)},
                str(c1),
                metadata={"origin": "unit_test"},
            )
            save_file(
                {"w": torch.tensor([[5.0, 6.0], [7.0, 8.0]]), "buf": torch.tensor([1, 2], dtype=torch.int64)},
                str(c2),
            )
            proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/average_checkpoints.py"), "--checkpoints", str(c1), str(c2), "--output", str(out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            with safe_open(str(out), framework="pt", device="cpu") as f:
                meta = f.metadata()
                self.assertEqual(meta["origin"], "unit_test")
                self.assertEqual(meta["averaged_count"], "2")
                self.assertEqual(meta["precision"], "float32")
                self.assertEqual(f.get_tensor("w").dtype, torch.float32)
                self.assertTrue(torch.allclose(f.get_tensor("w"), torch.tensor([[3.0, 4.0], [5.0, 6.0]])))
                self.assertTrue(torch.equal(f.get_tensor("buf"), torch.tensor([1, 2], dtype=torch.int64)))

    def test_average_pt_topk_by_metrics_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp"
            exp_dir.mkdir()
            for step, val in [(100, 10.0), (200, 2.0), (300, 4.0), (400, 20.0)]:
                torch.save({"model": {"w": torch.tensor([val])}, "step": step}, exp_dir / f"checkpoint-{step}.pt")
            metrics = [
                {"step": 100, "valid_loss": 0.9},
                {"step": 200, "valid_loss": 0.2},
                {"step": 300, "valid_loss": 0.3},
                {"step": 400, "valid_loss": 0.8},
            ]
            (exp_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            out = exp_dir / "averaged.safetensors"

            proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/average_checkpoints.py"), "--exp-dir", str(exp_dir), "--top-k", "2", "--output", str(out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            report = json.loads(proc.stdout)
            self.assertEqual(report["selected_valid_losses"], [0.2, 0.3])
            with safe_open(str(out), framework="pt", device="cpu") as f:
                self.assertTrue(torch.allclose(f.get_tensor("w"), torch.tensor([3.0])))


class TestVerifyTzfExport(unittest.TestCase):
    def test_verify_pass_under_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ok.tzf.gz"
            with gzip.open(p, "wb") as gf:
                gf.write(b"TZF3" + b"\x00" * 128)
            proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/verify_tzf_export.py"), str(p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            report = json.loads(proc.stdout)
            self.assertTrue(report["valid"])
            self.assertEqual(report["tzf_magic"], "TZF3")

    def test_verify_fail_over_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "big.tzf.gz"
            with gzip.open(p, "wb") as gf:
                gf.write(b"TZF3" + b"\x00" * 2048)
            proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/verify_tzf_export.py"), str(p), "--max-bytes", "10"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            report = json.loads(proc.stdout)
            self.assertFalse(report["valid"])
            self.assertTrue(any("Size gate failed" in e for e in report["errors"]))

    def test_verify_fail_corrupt_gzip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corrupt.tzf.gz"
            p.write_bytes(b"\x1f\x8b\x08\x00not-a-valid-gzip-stream")
            proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/verify_tzf_export.py"), str(p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            report = json.loads(proc.stdout)
            self.assertFalse(report["valid"])
            self.assertFalse(report["gzip_integrity_ok"])

    def test_verify_cli_smoke_detects_unk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p = tmp_path / "ok.tzf.gz"
            wav = tmp_path / "sample.wav"
            wav.write_bytes(b"RIFF")
            with gzip.open(p, "wb") as gf:
                gf.write(b"TZF3" + b"\x00" * 32)
            cli_ok = tmp_path / "cli_ok.sh"
            cli_ok.write_text("#!/usr/bin/env bash\necho '[PER] Rahul [/PER]'\n", encoding="utf-8")
            cli_ok.chmod(0o755)
            cli_bad = tmp_path / "cli_bad.sh"
            cli_bad.write_text("#!/usr/bin/env bash\necho 'hello <unk> world'\n", encoding="utf-8")
            cli_bad.chmod(0o755)

            res_ok = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/verify_tzf_export.py"), str(p), "--cli-bin", str(cli_ok), "--sample-wav", str(wav)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout)

            res_bad = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/verify_tzf_export.py"), str(p), "--cli-bin", str(cli_bad), "--sample-wav", str(wav)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("<unk>", res_bad.stdout)


if __name__ == "__main__":
    unittest.main()
