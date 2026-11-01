"""Tests of full fine-tuning, architecture changes, data split and saved evidence."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('lab10_experiment', HERE/'experiment.py')
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


class WorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(19)
        cls.state = resnet18(weights=None).state_dict()

    def test_variants_keep_initial_weights(self):
        baseline = experiment.build_model('baseline', self.state)
        for variant in experiment.VARIANTS:
            model = experiment.build_model(variant, self.state)
            for key, value in baseline.state_dict().items():
                expected=value[:,:,1:6,1:6] if variant=='kernel5' and key=='conv1.weight' else value
                self.assertTrue(torch.equal(model.state_dict()[key], expected), (variant,key))
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
            with torch.inference_mode():
                model.eval()
                self.assertEqual(tuple(model(torch.zeros(2,3,64,64)).shape),(2,2))
        self.assertEqual(experiment.build_model('reflection',self.state).conv1.padding_mode,'reflect')
        self.assertEqual(experiment.build_model('replicate',self.state).conv1.padding_mode,'replicate')
        self.assertEqual(experiment.build_model('dilation2',self.state).layer4[1].conv2.dilation,(2,2))

    def test_training_changes_backbone_and_classifier(self):
        model = experiment.build_model('baseline', self.state)
        before = {name:p.detach().clone() for name,p in model.named_parameters()}
        optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
        x=torch.randn(2,3,64,64);y=torch.tensor([0,1])
        loss=nn.functional.cross_entropy(model(x),y)
        loss.backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        optimizer.step()
        for name in ['conv1.weight','layer4.1.conv2.weight','fc.weight']:
            self.assertFalse(torch.equal(dict(model.named_parameters())[name],before[name]),name)

    def test_full_split_no_overlap_or_sampling(self):
        report=json.loads((HERE/'results_full/split_full.json').read_text())
        train={path for path,label in report['train']}
        validation={path for path,label in report['validation']}
        rejected={entry['path'] for entry in report['rejected']}
        self.assertEqual(len(train),19998)
        self.assertEqual(len(validation),5000)
        self.assertEqual(len(train|validation|rejected),25000)
        self.assertFalse(train&validation)
        self.assertFalse((train|validation)&rejected)
        self.assertEqual(len(rejected),2)

    def test_full_results_match_saved_predictions(self):
        for variant in experiment.VARIANTS:
            report=json.loads((HERE/'results_full'/f'{variant}.json').read_text())
            self.assertEqual(len(report['history']),2)
            self.assertEqual(report['train_size'],19998)
            self.assertEqual(report['validation_size'],5000)
            self.assertTrue(report['all_layers_trainable'])
            self.assertEqual(report['batch_size'],64)
            predictions=np.array(report['val_predictions']);truth=np.array(report['val_truth'])
            self.assertEqual(len(predictions),5000)
            self.assertAlmostEqual(float((predictions==truth).mean()),report['history'][-1]['val_acc'])

    def test_cpu_benchmark_records_measurements(self):
        report=json.loads((HERE/'results_full/cpu_benchmark.json').read_text())
        self.assertEqual(set(report),set(experiment.VARIANTS))
        for measurements in report.values():
            self.assertEqual(measurements['repeats'],4)
            self.assertGreater(measurements['train_step_median'],0)
            self.assertGreater(measurements['inference_step_median'],0)


    def test_evaluate_counts_last_partial_batch(self):
        from torch.utils.data import TensorDataset,DataLoader
        x=torch.tensor([[3.,-1.],[-1.,3.],[3.,-1.],[-1.,3.],[3.,-1.]])
        y=torch.tensor([0,1,0,0,1])
        model=nn.Identity()
        result=experiment.evaluate(model,DataLoader(TensorDataset(x,y),batch_size=2),torch.device('cpu'))
        self.assertEqual(len(result['predictions']),5)
        self.assertEqual(result['truth'],y.tolist())
        self.assertEqual(result['accuracy'],0.6)
        self.assertAlmostEqual(result['loss'],nn.functional.cross_entropy(x,y).item(),places=6)
        self.assertFalse(model.training)

    def test_dataset_rgb_and_normalization(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            Image.new('RGB',(9,7),(255,0,0)).save(root/'red.png')
            dataset=experiment.PetDataset(root,[('red.png',1)])
            image,label=dataset[0]
            self.assertEqual(tuple(image.shape),(3,224,224))
            self.assertEqual(label,1)
            expected=torch.tensor([(1-.485)/.229,(0-.456)/.224,(0-.406)/.225])
            torch.testing.assert_close(image[:,0,0],expected)


    def test_measured_improvement_over_baseline(self):
        scores={}
        for variant in experiment.VARIANTS:
            report=json.loads((HERE/'results_full'/f'{variant}.json').read_text())
            self.assertEqual(len(report['history']),2)
            truth=np.array(report['val_truth']);predictions=np.array(report['val_predictions'])
            scores[variant]=float((predictions==truth).mean())
        self.assertGreater(max(scores.values()),scores['baseline'],scores)


    def test_receptive_field_and_feature_stride(self):
        expected={'baseline':(435,32),'reflection':(435,32),'replicate':(435,32),'dilation2':(499,32),'kernel5':(433,32),'stride1':(243,16)}
        for name,values in expected.items():
            model=experiment.build_model(name,self.state)
            measured=experiment.receptive_field(model)
            self.assertEqual((measured['receptive_field'],measured['feature_stride']),values,name)
        stride_model=experiment.build_model('stride1',self.state)
        self.assertEqual(stride_model.layer2[0].conv1.stride,(1,1))
        self.assertEqual(stride_model.layer2[0].downsample[0].stride,(1,1))


    def test_notebook_contains_actual_experiment_implementation(self):
        import ast
        module=ast.parse((HERE/'experiment.py').read_text())
        expected={node.name:ast.dump(node) for node in module.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))}
        notebook=json.loads((HERE/'work.ipynb').read_text())
        found={}
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                for node in ast.parse(''.join(cell['source'])).body:
                    if isinstance(node,(ast.FunctionDef,ast.ClassDef)):found[node.name]=ast.dump(node)
        for name in ['prepare_split','PetDataset','build_model','evaluate','run_variant','receptive_field','cpu_benchmark']:
            self.assertEqual(found[name],expected[name],name)


    def test_saved_predictions_against_actual_trained_weights(self):
        data=HERE.parents[1]/'.lab-data'
        checkpoints=data/'lab10-checkpoints'
        if not (data/'PetImages').is_dir() or not all((checkpoints/f'{name}.pth').exists() for name in experiment.VARIANTS):
            self.skipTest('Local trained checkpoints and PetImages are needed for inference verification')
        split=json.loads((HERE/'results_full/split_full.json').read_text())
        indices=[0,1,13,64,255,1024,2048,4999]
        items=[split['validation'][index] for index in indices]
        dataset=experiment.PetDataset(data,items)
        images=torch.stack([dataset[i][0] for i in range(len(dataset))])
        for variant in experiment.VARIANTS:
            model=experiment.build_model(variant,self.state)
            checkpoint=torch.load(checkpoints/f'{variant}.pth',map_location='cpu',weights_only=False)
            model.load_state_dict(checkpoint['model']);model.eval()
            self.assertEqual(len(checkpoint['optimizer']['state']),len(list(model.parameters())))
            self.assertEqual({int(state['step'].item()) for state in checkpoint['optimizer']['state'].values()},{626},variant)
            with torch.inference_mode():predicted=model(images).argmax(1).tolist()
            report=json.loads((HERE/'results_full'/f'{variant}.json').read_text())
            self.assertEqual(predicted,[report['val_predictions'][i] for i in indices],variant)


if __name__ == '__main__':
    unittest.main(verbosity=2)
