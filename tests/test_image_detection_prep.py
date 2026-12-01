"""Tests for the image-detection data preparation (annotation validation, class mapping, grouped splits,
derived dataset integrity, raw data unchanged). Signal pipeline untouched.

Run: python -m unittest discover -s tests -v
"""

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.image_detection import config as C  # noqa: E402
from src.image_detection.annotations import parse_yolo_text, validate_image  # noqa: E402
from src.image_detection.prepare import sha256, verify_raw  # noqa: E402
from src.image_detection.splits import assign_splits, group_id, split_problems  # noqa: E402

HAVE_RAW = (C.RAW_ROOT / "high_resolution_welds").is_dir()
HAVE_DERIVED = (C.PROCESSED_ROOT / "manifest.csv").exists()


def write_case(d: Path, stem: str, w: int, h: int, yolo: str, shapes: list, json_size=None) -> tuple:
    Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(d / f"{stem}.jpg")
    jw, jh = json_size or (w, h)
    (d / f"{stem}.json").write_text(json.dumps({"imageWidth": jw, "imageHeight": jh, "imagePath": stem, "shapes": [
        {"label": lab, "points": pts, "shape_type": "rectangle"} for lab, pts in shapes]}), encoding="utf-8")
    (d / f"{stem}.yolo").write_text(yolo, encoding="utf-8")
    return d / f"{stem}.jpg", d / f"{stem}.yolo", d / f"{stem}.json"


class TestAnnotationValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_valid_box_kept_unchanged(self):
        f = write_case(self.tmp, "a", 100, 40, "3 0.200000 0.500000 0.200000 0.500000\n",
                       [("stain", [[10, 10], [30, 30]])])
        r = validate_image("high", "a", *f)
        self.assertEqual(r.events, [])
        self.assertEqual(len(r.boxes), 1)
        self.assertEqual(r.boxes[0].yolo(100, 40), "3 0.200000 0.500000 0.200000 0.500000")

    def test_degenerate_box_excluded_and_recorded(self):
        # the real case: 1-px-tall deposit centred on the top edge (half outside the image)
        f = write_case(self.tmp, "b", 111, 39, "2 0.5 0.5 0.2 0.5\n1 0.639640 0.000000 0.072072 0.025641\n",
                       [("discontinuity", [[44.4, 9.75], [66.6, 29.25]]), ("deposit", [[67, -1], [75, 0]])])
        r = validate_image("low", "b", *f)
        self.assertEqual([b.cls for b in r.boxes], [2])
        kinds = [e["event"] for e in r.events]
        self.assertIn("excluded_degenerate", kinds)

    def test_exact_one_pixel_box_kept(self):
        f = write_case(self.tmp, "c", 104, 39, "1 0.812500 0.012821 0.144231 0.025641\n",
                       [("deposit", [[77, 0], [92, 1]])])
        r = validate_image("low", "c", *f)
        self.assertEqual(len(r.boxes), 1)
        self.assertIn("kept_tiny_box", [e["event"] for e in r.events])

    def test_geometry_uses_actual_image_size_not_json_header(self):
        # JSON header swapped (as in every low-res _1 crop): boxes still validated against the real size
        f = write_case(self.tmp, "d", 110, 38, "0 0.500000 0.500000 0.100000 0.200000\n",
                       [("pore", [[49.5, 15.2], [60.5, 22.8]])], json_size=(38, 110))
        r = validate_image("low", "d", *f)
        self.assertEqual((r.width, r.height), (110, 38))
        self.assertEqual(r.events, [])

    def test_clipping_and_mismatch_recorded(self):
        f = write_case(self.tmp, "e", 100, 40, "0 0.980000 0.500000 0.100000 0.500000\n",
                       [("stain", [[93, 10], [103, 30]])])
        r = validate_image("high", "e", *f)
        kinds = [e["event"] for e in r.events]
        self.assertIn("clipped_to_image", kinds)
        self.assertIn("class_mismatch_json", kinds)
        self.assertLessEqual(r.boxes[0].x2, 100)

    def test_malformed_yolo_rejected(self):
        with self.assertRaises(ValueError):
            parse_yolo_text("0 0.5 0.5 0.1\n")


class TestClassMapping(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(C.CLASS_NAMES, ["pore", "deposit", "discontinuity", "stain"])
        self.assertEqual(C.CLASS_IDS, {"pore": 0, "deposit": 1, "discontinuity": 2, "stain": 3})

    @unittest.skipUnless(HAVE_RAW, "raw dataset not available")
    def test_matches_dataset_own_mapping(self):
        text = (C.RAW_ROOT / "create_kfold.py").read_text(encoding="utf-8")
        found = dict((k, int(v)) for k, v in re.findall(r'"(\w+)":\s*(\d)', text))
        self.assertEqual(found, C.CLASS_IDS)

    @unittest.skipUnless(HAVE_DERIVED, "derived dataset not built")
    def test_dataset_yaml_names(self):
        y = (C.PROCESSED_ROOT / "dataset.yaml").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^\s+(\d): (\w+)$", y, re.M), [(str(i), c) for i, c in enumerate(C.CLASS_NAMES)])


class TestSplits(unittest.TestCase):
    def frame(self):
        rows = []
        for k in range(60):
            for crop in (0, 1):
                rows.append({"resolution": "low", "stem": f"2009{k % 10:02d}_1000{k:02d}_0000000001_CAM1_NG_{crop}",
                             "n_pore": int(k % 4 == 0), "n_boxes": 3})
        for k in range(40):
            rows.append({"resolution": "high", "stem": f"{25 + k % 3}_{k}", "n_pore": int(k % 5 == 0), "n_boxes": 5})
        return pd.DataFrame(rows)

    def test_group_id(self):
        self.assertEqual(group_id("200905_161420_0000000008_CAM1_NG_0", "low"),
                         group_id("200905_161420_0000000008_CAM1_NG_1", "low"))
        self.assertNotEqual(group_id("25_1", "high"), group_id("25_2", "high"))
        with self.assertRaises(ValueError):
            group_id("not_a_low_name", "low")

    def test_pairs_together_and_deterministic(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b = assign_splits(self.frame()), assign_splits(self.frame())
            c = assign_splits(self.frame(), seed=7)
        self.assertEqual(split_problems(a), [])
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(a.split.equals(c.split))
        self.assertTrue((a.groupby("group").split.nunique() == 1).all())

    def test_problem_detection(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = assign_splits(self.frame())
        i = a.index[(a.resolution == "low")][0]
        j = a.index[(a.group == a.loc[i, "group"]) & (a.index != i)][0]
        a.loc[j, "split"] = "test" if a.loc[i, "split"] != "test" else "train"
        self.assertTrue(any("span" in p for p in split_problems(a)))


@unittest.skipUnless(HAVE_RAW and HAVE_DERIVED, "raw or derived dataset not available")
class TestDerivedDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.man = pd.read_csv(C.PROCESSED_ROOT / "manifest.csv")

    def test_no_acquisition_crosses_splits_from_files(self):
        """Re-derive groups from the derived folders' file names (independent of the manifest)."""
        where = {}
        for s in ("train", "val", "test"):
            for p in (C.PROCESSED_ROOT / "images" / s).glob("*.jpg"):
                m = re.match(r"^(\d{6}_\d{6}_\d{10}_CAM\d+)_[A-Z]+_\d+$", p.stem)
                if m:
                    where.setdefault(m.group(1), set()).add(s)
        self.assertEqual(len(where), 1000)
        self.assertTrue(all(len(v) == 1 for v in where.values()))

    def test_every_image_once_and_counts(self):
        stems = [p.stem for s in ("train", "val", "test") for p in (C.PROCESSED_ROOT / "images" / s).glob("*.jpg")]
        self.assertEqual(len(stems), 3022)
        self.assertEqual(len(set(stems)), 3022)
        self.assertEqual(int(self.man.n_boxes.sum()), 22411)          # 22,412 raw boxes - 1 excluded degenerate
        self.assertEqual(split_problems(self.man), [])

    def test_labels_valid(self):
        n = 0
        for s in ("train", "val", "test"):
            for lab in (C.PROCESSED_ROOT / "labels" / s).glob("*.txt"):
                for cls, xc, yc, w, h in parse_yolo_text(lab.read_text(encoding="utf-8")):
                    n += 1
                    self.assertIn(cls, range(4))
                    self.assertTrue(0 < w <= 1 and 0 < h <= 1)
                    self.assertTrue(xc - w / 2 >= -1e-6 and xc + w / 2 <= 1 + 1e-6)
                    self.assertTrue(yc - h / 2 >= -1e-6 and yc + h / 2 <= 1 + 1e-6)
        self.assertEqual(n, 22411)

    def test_images_are_byte_identical_copies(self):
        ref = pd.read_csv(C.RAW_MANIFEST).set_index("path").sha256
        for row in self.man.sample(60, random_state=0).itertuples():
            src = f"{C.RESOLUTION_DIRS[row.resolution]}/{row.stem}.jpg"
            self.assertEqual(sha256(C.PROCESSED_ROOT / "images" / row.split / f"{row.stem}.jpg"), ref[src])

    def test_raw_dataset_unchanged(self):
        self.assertTrue(verify_raw(create=False)["identical"])


if __name__ == "__main__":
    unittest.main()
