"""Tests for scripts/audit_image_dataset.py on a tiny synthetic folder that mimics the LoHi-WELD layout.

The test images are random noise created here; they are fixtures for the audit logic only and say
nothing about the real dataset. Run: python -m unittest discover -s tests -v
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import audit_image_dataset as A  # noqa: E402

REAL_ROOT = A.DEFAULT_ROOT
HAVE_REAL = (REAL_ROOT / "high_resolution_welds").is_dir()


def save_img(path: Path, w: int, h: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path, quality=95)


def labelme(stem: str, w: int, h: int, shapes: list[tuple[str, list]]) -> dict:
    return {"version": "5.1.1", "flags": {}, "imagePath": stem, "imageData": "", "imageWidth": w, "imageHeight": h,
            "shapes": [{"label": lab, "points": pts, "group_id": "null", "shape_type": "rectangle", "flags": {}}
                       for lab, pts in shapes]}


def yolo_lines(shapes, w, h) -> str:
    out = []
    for lab, ((xa, ya), (xb, yb)) in shapes:
        x1, x2, y1, y2 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
        out.append(f"{A.CLASS_IDS[lab]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return "\n".join(out) + "\n"


def write_item(d: Path, stem: str, w: int, h: int, seed: int, shapes, json_size=None, yolo=True) -> None:
    save_img(d / f"{stem}.jpg", w, h, seed)
    jw, jh = json_size or (w, h)
    (d / f"{stem}.json").write_text(json.dumps(labelme(stem, jw, jh, shapes)), encoding="utf-8")
    if yolo:
        (d / f"{stem}.yolo").write_text(yolo_lines(shapes, w, h), encoding="utf-8")


class TinyDataset(unittest.TestCase):
    """high: 3 images (one exact duplicate of another); low: 2 acquisitions x 2 crops + 1 corrupt image."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        r = cls.root = cls.tmp / "weld-dataset"
        hi, lo = r / "high_resolution_welds", r / "low_resolution_welds"
        hi.mkdir(parents=True)
        lo.mkdir()
        box = [("pore", [[10, 5], [20, 15]]), ("stain", [[40, 10], [30, 2]])]   # second box given reversed
        write_item(hi, "25_1", 80, 20, 1, box)
        write_item(hi, "25_2", 80, 20, 2, [("discontinuity", [[0, 0], [8, 20]])])
        for ext in (".jpg", ".json", ".yolo"):                                    # exact duplicate of 25_1
            shutil.copy(hi / f"25_1{ext}", hi / f"26_9{ext}")
        a, b = "200905_161420_0000000008_CAM1_NG", "200906_101010_0000000001_CAM1_OK"
        write_item(lo, f"{a}_0", 40, 10, 3, [("deposit", [[1, 1], [5, 5]])])
        write_item(lo, f"{a}_1", 30, 10, 4, [("pore", [[2, 2], [4, 4]])], json_size=(10, 30))   # swapped size
        write_item(lo, f"{b}_0", 40, 10, 5, [], yolo=False)                       # no boxes, missing yolo
        write_item(lo, f"{b}_1", 30, 10, 6, [("deposit", [[3, -1], [6, 0]])])    # box outside image
        (lo / "200907_000000_0000000001_CAM1_NG_0.jpg").write_bytes(b"not a jpeg")  # corrupt, no annotations
        # official-style split for low: test holds a_0, trainval holds a_1 -> acquisition leak
        k = r / "kfold_low"
        for sub, stems in [("test", [f"{a}_0"])] + [(f"fold{i}/{s}", st) for i in range(5) for s, st in
                                                    (("val", [f"{a}_1"] if i == 0 else [f"{b}_1"] if i == 1 else []),
                                                     ("train", [f"{b}_1"] if i == 0 else [f"{a}_1"] if i == 1 else
                                                      [f"{a}_1", f"{b}_1"]))]:
            (k / sub / "images").mkdir(parents=True, exist_ok=True)
            (k / sub / "labels").mkdir(parents=True, exist_ok=True)
            for s in stems:
                shutil.copy(lo / f"{s}.jpg", k / sub / "images" / f"{s}.jpg")
                shutil.copy(lo / f"{s}.yolo", k / sub / "labels" / f"{s}.txt")
        cls.before = {p: p.read_bytes() for p in r.rglob("*") if p.is_file()}
        cls.res = A.audit(r, out=None, figures=False, verbose=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def row(self, stem):
        return self.res.inventory.set_index("stem").loc[stem]

    def test_dataset_not_modified(self):
        after = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(after, self.before)

    def test_counts_and_formats(self):
        t = self.res.summary["totals"]
        self.assertEqual(t["images"], 8)
        self.assertEqual(t["undecodable_images"], 1)
        self.assertEqual(t["formats"], {"JPEG": 7})
        self.assertEqual(t["missing_yolo"], 2)          # the corrupt image and b_0
        self.assertEqual(t["boxes_per_class"], {"pore": 3, "deposit": 2, "discontinuity": 1, "stain": 2})

    def test_corrupt_image_detected(self):
        r = self.row("200907_000000_0000000001_CAM1_NG_0")
        self.assertFalse(r.decodable)
        self.assertIn("missing json annotation", r.problems)

    def test_annotation_problems(self):
        self.assertIn("json image size differs from actual", self.row("200905_161420_0000000008_CAM1_NG_1").problems)
        self.assertIn("box outside image", self.row("200906_101010_0000000001_CAM1_OK_1").problems)
        self.assertEqual(self.row("200906_101010_0000000001_CAM1_OK_0").n_boxes, 0)
        self.assertTrue(bool(self.row("25_1").yolo_matches_json))

    def test_class_distribution(self):
        cd = self.res.class_distribution.set_index(["resolution", "class"])
        self.assertEqual(cd.loc[("high", "pore"), "boxes"], 2)
        self.assertEqual(cd.loc[("high", "pore"), "images_containing_class"], 2)
        self.assertEqual(cd.loc[("high", "discontinuity"), "images_with_only_this_class"], 1)
        self.assertEqual(cd.loc[("low", "(no boxes)"), "images_containing_class"], 1)

    def test_exact_duplicate_found(self):
        d = self.res.duplicates
        ex = d[d.type == "exact"]
        self.assertEqual(len(ex), 1)
        self.assertEqual({ex.iloc[0].file_a, ex.iloc[0].file_b},
                         {"high_resolution_welds/25_1.jpg", "high_resolution_welds/26_9.jpg"})
        self.assertFalse((d.type == "near (candidate)").any())    # random-noise images are not similar

    def test_group_leakage_detected(self):
        low = self.res.summary["official_splits"]["checks"]["low"]
        self.assertEqual(low["test_trainval_overlap_images"], 0)
        self.assertEqual(low["groups_shared_test_and_trainval"], 1)
        self.assertEqual(low["test_images_whose_group_is_also_in_trainval"], 1)
        cp = self.res.summary["official_splits"]["copies_vs_source"]["low"]
        self.assertEqual(cp["copies_differing_from_source"], 0)
        self.assertEqual(cp["labels_differing_from_source_yolo"], 0)


class TestHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_group_key(self):
        g, _ = A.group_key("200905_161420_0000000008_CAM1_NG_1", "low")
        self.assertEqual(g, "200905_161420_0000000008_CAM1")
        self.assertEqual(A.group_key("200905_161420_0000000008_CAM1_NG_0", "low")[0], g)
        self.assertEqual(A.group_key("27_13", "high")[0], "prefix 27")

    def test_yolo_json_agreement(self):
        boxes = [{"label": "stain", "x1": 10.0, "y1": 4.0, "x2": 30.0, "y2": 14.0}]
        self.assertTrue(A.yolo_matches_json(boxes, [(3, 0.25, 0.45, 0.25, 0.5)], 80, 20))
        self.assertFalse(A.yolo_matches_json(boxes, [(0, 0.25, 0.45, 0.25, 0.5)], 80, 20))   # wrong class
        self.assertFalse(A.yolo_matches_json(boxes, [], 80, 20))

    def test_dhash_identical_and_different(self):
        save_img(self.tmp / "a.jpg", 64, 32, 1)
        shutil.copy(self.tmp / "a.jpg", self.tmp / "b.jpg")
        save_img(self.tmp / "c.jpg", 64, 32, 2)
        ha, hb, hc = (A.dhash(self.tmp / n) for n in ("a.jpg", "b.jpg", "c.jpg"))
        self.assertEqual(ha, hb)
        self.assertGreater(bin(ha ^ hc).count("1"), A.NEAR_DHASH_MAX)

    def test_near_duplicate_needs_close_pixels(self):
        base = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (32, 1))
        Image.fromarray(base).convert("RGB").save(self.tmp / "g1.png")
        Image.fromarray(np.clip(base.astype(int) + 3, 0, 255).astype(np.uint8)).convert("RGB").save(self.tmp / "g2.png")
        Image.fromarray(base // 2).convert("RGB").save(self.tmp / "g3.png")                # same gradient, darker
        paths = [self.tmp / f"g{i}.png" for i in (1, 2, 3)]
        h = np.array([A.dhash(p) for p in paths], dtype=np.uint64)
        pairs = {(i, j) for i, j, _, _ in A.near_duplicate_candidates(paths, h)}
        self.assertIn((0, 1), pairs)                 # brightness shift of 3 levels -> candidate
        self.assertNotIn((0, 2), pairs)


@unittest.skipUnless(HAVE_REAL, "LoHi-WELD not downloaded")
class TestRealDatasetQuick(unittest.TestCase):
    """Cheap checks on the real files (no full audit run)."""

    def test_file_counts_and_triplets(self):
        for res, d in A.RESOLUTION_DIRS.items():
            files = list((REAL_ROOT / d).iterdir())
            stems = {p.stem for p in files}
            self.assertEqual(len(files), 3 * len(stems), res)       # every stem has .jpg, .json, .yolo
        self.assertEqual(len(list((REAL_ROOT / "high_resolution_welds").glob("*.jpg"))), 1022)
        self.assertEqual(len(list((REAL_ROOT / "low_resolution_welds").glob("*.jpg"))), 2000)

    def test_saved_summary_matches_files(self):
        p = A.DEFAULT_OUT / "dataset_summary.json"
        if not p.exists():
            self.skipTest("audit outputs not generated")
        s = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(s["totals"]["images"], 3022)
        self.assertEqual(s["by_resolution"]["high"]["images"], 1022)
        self.assertEqual(s["by_resolution"]["low"]["images"], 2000)


if __name__ == "__main__":
    unittest.main()
