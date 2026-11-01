import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent

def definitions(*names):
    """Load tested notebook definitions without training or downloading data."""
    notebook = json.loads((HERE / 'work.ipynb').read_text())
    namespace = dict(np=np, cv2=cv2, Path=Path,
                     SEED=42, LEARNING_RATE=0.03, EPOCHS=5000,
                     POINTS_PER_CLASS=100, NUM_CLASSES=3)
    found = set()
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                module = ast.Module(body=[node], type_ignores=[])
                exec(compile(module, str(HERE / 'work.ipynb'), 'exec'), namespace)
                found.add(node.name)
    if found != set(names):
        raise AssertionError(f'Missing definitions: {set(names) - found}')
    return namespace


class WorkTests(unittest.TestCase):
    def test_notebook_is_readable(self):
        notebook = json.loads((HERE / 'work.ipynb').read_text())
        self.assertEqual(notebook['nbformat'], 4)
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertFalse(any(o.get('output_type') == 'error' for o in cell.get('outputs', [])))

    def test_threshold_boundary(self):
        threshold = definitions('demo_simple_threshold')['demo_simple_threshold']
        pixels = np.array([[0, 119, 120, 121, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(threshold(pixels, 120), [[0, 0, 0, 255, 255]])

    def test_demo_image_range(self):
        image = definitions('create_threshold_demo_image')['create_threshold_demo_image']()
        self.assertEqual(image.shape, (240, 360))
        self.assertEqual(image.dtype, np.uint8)


    def test_image_statistics(self):
        info = definitions('image_info')['image_info']
        image = np.array([[[0, 10, 20], [10, 20, 30]]], dtype=np.uint8)
        result = info(image)
        self.assertEqual(result['shape'], (1, 2, 3))
        self.assertEqual(result['minimum'], 0)
        self.assertEqual(result['maximum'], 30)
        np.testing.assert_allclose(result['channel_mean'], [5, 15, 25])
        with self.assertRaises(ValueError):
            info(np.array([]))

    def test_red_segmentation_wraparound(self):
        segment = definitions('red_mask_bgr')['red_mask_bgr']
        hsv = np.array([[[0,255,255], [179,255,255], [60,255,255], [0,0,255], [0,255,0]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        np.testing.assert_array_equal(segment(bgr), [[255,255,0,0,0]])

    def test_mean_bgr(self):
        mean = definitions('mean_color_bgr')['mean_color_bgr']
        image = np.array([[[0,10,20],[20,30,40]]],dtype=np.uint8)
        np.testing.assert_allclose(mean(image), [10,20,30])

    def test_batch_preserves_tree_both_formats_and_blur(self):
        ns = definitions('mean_color_bgr','batch_process_opencv')
        process = ns['batch_process_opencv']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);source = root/'input'/'class_a'/'nested';source.mkdir(parents=True)
            image = np.random.default_rng(7).integers(0,256,(80,100,3),dtype=np.uint8)
            cv2.imwrite(str(source/'same.png'), image)
            cv2.imwrite(str(source/'same.jpg'), image)
            (source/'broken.png').write_bytes(b'not an image')
            for blur in [False, True]:
                destination = root/str(blur)
                report = process(root/'input', destination, target_size=(60,40),use_blur=blur)
                self.assertEqual(len(report['images']),2)
                self.assertEqual(report['unreadable'],['class_a/nested/broken.png'])
                for record in report['images']:
                    color=cv2.imread(str(destination/record['color']))
                    gray=cv2.imread(str(destination/record['gray']),cv2.IMREAD_GRAYSCALE)
                    self.assertEqual(color.shape,(40,60,3))
                    self.assertEqual(gray.shape,(40,60))
                    np.testing.assert_array_equal(gray,cv2.cvtColor(color,cv2.COLOR_BGR2GRAY))
                    self.assertEqual(Path(record['color']).parent,Path('class_a/nested'))
                    np.testing.assert_allclose(record['mean_bgr'],color.mean(axis=(0,1)))
            original=cv2.imread(str(root/'False/class_a/nested/same.png_color.png'))
            smoothed=cv2.imread(str(root/'True/class_a/nested/same.png_color.png'))
            self.assertLess(cv2.Laplacian(smoothed,cv2.CV_64F).var(),cv2.Laplacian(original,cv2.CV_64F).var())
            with self.assertRaises(ValueError):
                process(root/'input',root/'input'/'output')

    def test_saved_batch_results_exist(self):
        report=json.loads((HERE/'results_batch/summary.json').read_text())
        for key, directory in [('False','no_blur'),('True','blur')]:
            self.assertEqual(len(report[key]['images']),4)
            for record in report[key]['images']:
                self.assertTrue((HERE/'results_batch'/directory/record['color']).is_file())
                self.assertTrue((HERE/'results_batch'/directory/record['gray']).is_file())


    def test_histogram_function(self):
        import matplotlib
        matplotlib.use('Agg')
        from unittest.mock import patch
        analyze=definitions('load_and_analyze_image')['load_and_analyze_image']
        with tempfile.TemporaryDirectory() as directory:
            image=np.array([[0,0,127],[128,255,255]],dtype=np.uint8)
            path=Path(directory)/'gray.png';cv2.imwrite(str(path),image)
            with patch('matplotlib.pyplot.show'):
                _,gray,histogram=analyze(path)
            np.testing.assert_array_equal(gray,image)
            self.assertEqual(int(histogram.sum()),6)
            self.assertEqual(histogram[0],2)
            self.assertEqual(histogram[255],2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
