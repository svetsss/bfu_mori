import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

HERE = Path(__file__).resolve().parent


class WorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads((HERE / "work.ipynb").read_text(encoding="utf-8"))
        cls.code_cells = [cell for cell in cls.notebook["cells"] if cell["cell_type"] == "code"]

    def definitions(self, *names, **namespace):
        """Load notebook functions without running inference or downloading files."""
        functions = []
        for cell in self.code_cells:
            tree = ast.parse("".join(cell["source"]))
            functions.extend(
                node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names
            )
        self.assertCountEqual([node.name for node in functions], names)
        module = ast.Module(body=functions, type_ignores=[])
        exec(compile(module, str(HERE / "work.ipynb"), "exec"), namespace)
        return namespace

    def test_notebook_has_saved_results(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertTrue(self.code_cells)
        for cell in self.code_cells:
            ast.parse("".join(cell["source"]))
            self.assertIsNotNone(cell["execution_count"])
            self.assertFalse(any(output["output_type"] == "error" for output in cell["outputs"]))
        self.assertTrue(any(
            "image/jpeg" in output.get("data", {})
            for cell in self.code_cells for output in cell["outputs"]
        ))

    def test_inference_uses_cpu_and_class_filter(self):
        path = Path("frame.jpg")
        model = Mock(names={44: "spoon"})
        data = Mock()
        data.cpu.return_value.tolist.return_value = [[2, 4, 8, 12, 0.75, 44]]
        model.predict.return_value = [
            SimpleNamespace(boxes=SimpleNamespace(data=data), speed={"inference": 20.0})
        ]
        detect = self.definitions("detect", model=model)["detect"]

        predictions, timings = detect([path], size=960, confidence=0.05, classes=[44])

        model.predict.assert_called_once_with(
            source="frame.jpg", device="cpu", imgsz=960, conf=0.05, iou=0.70,
            classes=[44], verbose=False,
        )
        self.assertEqual(predictions, {path: [("spoon", (2, 4, 8, 12), 0.75)]})
        self.assertEqual(timings, [20.0])

    def test_iou_calculates_overlap(self):
        box_iou = self.definitions("box_iou")["box_iou"]
        box = (0, 0, 10, 10)
        self.assertEqual(box_iou(box, box), 1.0)
        self.assertAlmostEqual(box_iou(box, (5, 0, 15, 10)), 1 / 3)
        self.assertEqual(box_iou(box, (10, 0, 20, 10)), 0.0)

    def test_matching_excludes_low_confidence_and_counts_duplicates(self):
        match_frame = self.definitions("box_iou", "match_frame")["match_frame"]
        first = (0, 0, 10, 10)
        second = (20, 20, 30, 30)
        annotations = [("spoon", first), ("spoon", second)]
        detections = [
            ("spoon", first, 0.55),
            ("spoon", second, 0.20),
            ("knife", second, 0.95),
            ("spoon", first, 0.85),
        ]

        true, false, missed = match_frame(annotations, detections, "spoon", 0.25)

        self.assertEqual(true, [(first, 0.85, first)])
        self.assertEqual(false, [(first, 0.55)])
        self.assertEqual(missed, [second])


if __name__ == "__main__":
    unittest.main(verbosity=2)
