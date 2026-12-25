"""Unit tests for src/utils/{config,seed,logging}.py."""

from __future__ import annotations

import csv
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.utils.config import config_hash, deep_merge, load_config
from src.utils.device import get_device, get_device_str
from src.utils.logging import EXPERIENCE_COLUMNS, log_experience
from src.utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestConfig(unittest.TestCase):
    def test_load_base_and_reference_inherit(self) -> None:
        base = load_config(REPO_ROOT / "configs" / "base.yaml")
        ref = load_config(REPO_ROOT / "configs" / "ablation" / "A00_reference.yaml")

        self.assertNotIn("inherit", ref)
        self.assertEqual(base, ref)
        self.assertEqual(config_hash(base), config_hash(ref))

    def test_deep_merge_preserves_siblings(self) -> None:
        clahe_cfg = load_config(
            REPO_ROOT / "configs" / "preprocessing" / "clahe_L_2.yaml"
        )
        self.assertTrue(clahe_cfg["preprocessing"]["clahe"]["enabled"])
        self.assertEqual(clahe_cfg["preprocessing"]["clahe"]["clip_limit"], 2.0)
        self.assertEqual(clahe_cfg["preprocessing"]["clahe"]["grid"], 8)
        # Sibling keys from base.yaml must be preserved
        self.assertFalse(clahe_cfg["preprocessing"]["reinhard"]["enabled"])
        self.assertFalse(clahe_cfg["preprocessing"]["resize"]["enabled"])
        self.assertEqual(clahe_cfg["model"]["epochs"], 30)

    def test_config_hash_stability_and_sensitivity(self) -> None:
        cfg_a = {"b": 2, "a": {"y": 1, "x": 0}}
        cfg_b = {"a": {"x": 0, "y": 1}, "b": 2}
        cfg_c = {"a": {"x": 99, "y": 1}, "b": 2}

        h_a = config_hash(cfg_a)
        h_b = config_hash(cfg_b)
        h_c = config_hash(cfg_c)

        self.assertEqual(len(h_a), 8)
        self.assertEqual(h_a, h_b)
        self.assertNotEqual(h_a, h_c)
        self.assertEqual(len(config_hash(cfg_a, length=12)), 12)

    def test_circular_inheritance_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            a = tmp_dir / "a.yaml"
            b = tmp_dir / "b.yaml"
            a.write_text("inherit: b.yaml\nseed: 1\n", encoding="utf-8")
            b.write_text("inherit: a.yaml\nseed: 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(a)

    def test_deep_merge_does_not_mutate_inputs(self) -> None:
        base = {"nested": {"a": 1}}
        override = {"nested": {"b": 2}}
        merged = deep_merge(base, override)
        self.assertEqual(merged, {"nested": {"a": 1, "b": 2}})
        self.assertEqual(base, {"nested": {"a": 1}})
        self.assertEqual(override, {"nested": {"b": 2}})


class TestSeed(unittest.TestCase):
    def test_reproducibility_and_deterministic_flags(self) -> None:
        set_seed(42, deterministic=True)
        py_1 = [random.random() for _ in range(5)]
        np_1 = np.random.rand(5)
        th_1 = torch.rand(5)

        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())

        set_seed(42, deterministic=True)
        py_2 = [random.random() for _ in range(5)]
        np_2 = np.random.rand(5)
        th_2 = torch.rand(5)

        self.assertEqual(py_1, py_2)
        np.testing.assert_array_equal(np_1, np_2)
        self.assertTrue(torch.equal(th_1, th_2))

    def test_non_deterministic_mode(self) -> None:
        set_seed(0, deterministic=False)
        self.assertFalse(torch.backends.cudnn.deterministic)
        self.assertTrue(torch.backends.cudnn.benchmark)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        # Restore deterministic default for safety
        set_seed(0, deterministic=True)


class TestLogging(unittest.TestCase):
    def test_schema_matches_experiences_csv(self) -> None:
        real_csv = REPO_ROOT / "results" / "experiences.csv"
        with real_csv.open("r", encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh))
        self.assertEqual(tuple(header), EXPERIENCE_COLUMNS)

    def test_append_preserves_existing_rows_and_columns(self) -> None:
        real_csv = REPO_ROOT / "results" / "experiences.csv"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_csv = Path(tmp) / "experiences.csv"
            shutil.copy2(real_csv, tmp_csv)

            first = log_experience(
                {
                    "member": "Monsef",
                    "experiment": "A00_reference",
                    "config_file": "configs/ablation/A00_reference.yaml",
                    "config_hash": "abcd1234",
                    "model": "yolo11s-seg",
                    "seed": 0,
                    "epochs": 30,
                    "imgsz": 1024,
                    "map50": 0.812,
                    "notes": "baseline, first run",
                },
                csv_path=tmp_csv,
            )
            second = log_experience(
                {
                    "member": "Monsef",
                    "experiment": "clahe_L_2",
                    "config_file": "configs/preprocessing/clahe_L_2.yaml",
                    "config_hash": "ef567890",
                    "model": "yolo11s-seg",
                    "seed": 1,
                    "epochs": 30,
                    "imgsz": 1024,
                    "map50": 0.835,
                },
                csv_path=tmp_csv,
            )

            self.assertTrue(first["run_id"])
            self.assertTrue(first["date"])
            self.assertTrue(first["git_commit"])
            self.assertTrue(second["run_id"])

            with tmp_csv.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
                fh.seek(0)
                header = next(csv.reader(fh))

            self.assertEqual(tuple(header), EXPERIENCE_COLUMNS)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["experiment"], "A00_reference")
            self.assertEqual(rows[0]["notes"], "baseline, first run")
            self.assertEqual(rows[0]["map50"], "0.812")
            self.assertEqual(rows[1]["experiment"], "clahe_L_2")
            self.assertEqual(rows[1]["seed"], "1")

    def test_append_without_trailing_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_csv = Path(tmp) / "experiences.csv"
            # Write header without trailing newline
            tmp_csv.write_text(",".join(EXPERIENCE_COLUMNS), encoding="utf-8")

            log_experience({"experiment": "test_no_nl", "seed": 0}, csv_path=tmp_csv)

            with tmp_csv.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["experiment"], "test_no_nl")

    def test_unknown_column_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_csv = Path(tmp) / "experiences.csv"
            with self.assertRaises(ValueError):
                log_experience({"unknown_metric": 1.0}, csv_path=tmp_csv)

    def test_member_autofilled_from_git_user(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_csv = Path(tmp) / "experiences.csv"
            with patch("src.utils.logging.get_git_user", return_value="Oussama KHALDI"):
                logged = log_experience({"experiment": "auto_member"}, csv_path=tmp_csv)
            self.assertEqual(logged["member"], "Oussama KHALDI")

            with patch("src.utils.logging.get_git_user", return_value="Oussama KHALDI"):
                explicit = log_experience(
                    {"experiment": "explicit_member", "member": "Monsef"},
                    csv_path=tmp_csv,
                )
            self.assertEqual(explicit["member"], "Monsef")


class TestDevice(unittest.TestCase):
    def test_auto_selects_cpu_without_cuda(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(get_device(), torch.device("cpu"))
            self.assertEqual(get_device("auto"), torch.device("cpu"))
            self.assertEqual(get_device_str(), "cpu")

    def test_auto_selects_cuda_when_available(self) -> None:
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(get_device(), torch.device("cuda"))
            self.assertEqual(get_device("auto"), torch.device("cuda"))
            self.assertEqual(get_device_str(), "cuda")

    def test_cuda_request_falls_back_to_cpu_with_warning(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertWarns(RuntimeWarning):
                dev = get_device("cuda")
            self.assertEqual(dev, torch.device("cpu"))

    def test_explicit_cpu_honored_even_with_cuda(self) -> None:
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(get_device("cpu"), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
