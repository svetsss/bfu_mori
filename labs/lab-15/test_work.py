import ast
import json
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


class WorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        notebook = json.loads((HERE / "work.ipynb").read_text(encoding="utf-8"))
        cls.code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]

    def definitions(self, *names):
        """Load notebook definitions without downloading data or training."""
        nodes = []
        for cell in self.code:
            tree = ast.parse("".join(cell["source"]))
            nodes.extend(
                node for node in tree.body
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
            )
        self.assertCountEqual([node.name for node in nodes], names)
        namespace = {"torch": torch, "nn": nn, "F": F, "LATENT_DIM": 64}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(HERE / "work.ipynb"), "exec"), namespace)
        return namespace

    def test_notebook_has_executed_outputs(self):
        self.assertTrue(self.code)
        for cell in self.code:
            ast.parse("".join(cell["source"]))
            self.assertIsNotNone(cell["execution_count"])
            self.assertFalse(any(output["output_type"] == "error" for output in cell["outputs"]))
        figures = sum("image/png" in output.get("data", {}) for cell in self.code for output in cell["outputs"])
        self.assertGreaterEqual(figures, 8)

    def test_dcgan_shapes_and_conditioning(self):
        torch.manual_seed(42)
        modules = self.definitions("Generator", "Discriminator")
        noise = torch.randn(4, 64)
        labels = torch.tensor([0, 3, 5, 9])
        other = (labels + 1) % 10

        with torch.no_grad():
            generator = modules["Generator"]().eval()
            generated = generator(noise)
            self.assertEqual(generated.shape, (4, 1, 28, 28))
            self.assertLessEqual(generated.abs().max().item(), 1)
            self.assertEqual(modules["Discriminator"]().eval()(generated).shape, (4,))

            conditional = modules["Generator"](conditional=True).eval()
            generated = conditional(noise, labels)
            self.assertFalse(torch.allclose(generated, conditional(noise, other)))
            discriminator = modules["Discriminator"](conditional=True).eval()
            scores = discriminator(generated, labels)
            self.assertEqual(scores.shape, (4,))
            self.assertFalse(torch.allclose(scores, discriminator(generated, other)))

    def test_pairwise_mse_and_pair_count(self):
        pairwise_mse = self.definitions("pairwise_mse")["pairwise_mse"]
        images = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]).reshape(3, 1, 1, 2)
        torch.testing.assert_close(pairwise_mse(images), torch.tensor([0.5, 1.0, 0.5]))
        self.assertEqual(pairwise_mse(torch.zeros(32, 1, 28, 28)).numel(), 496)

    def test_restoration_shapes_and_noise_range(self):
        modules = self.definitions("Restorer", "corrupt", "image_mse")
        inputs = torch.zeros(2, 1, 28, 28)
        noise = torch.ones_like(inputs) * 2
        noisy = modules["corrupt"](inputs, 0.9, noise)
        torch.testing.assert_close(noisy, torch.ones_like(inputs))
        self.assertAlmostEqual(modules["image_mse"](inputs, noisy), 0.25)
        with torch.no_grad():
            restored = modules["Restorer"]().eval()(noisy)
        self.assertEqual(restored.shape, inputs.shape)
        self.assertLessEqual(restored.abs().max().item(), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
