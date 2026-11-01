"""Full-dataset ResNet18 experiments. Run from this folder or with --data."""
import argparse
import copy
import hashlib
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18

SEED = 42
EPOCHS = 2
BATCH_SIZE = 64
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
VARIANTS = ['baseline', 'reflection', 'replicate', 'dilation2', 'kernel5', 'stride1']


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def prepare_split(data, report_dir):
    """Check every image, exclude unreadable files only, use all remaining files."""
    items, rejected = [], []
    for label, name in enumerate(['Cat', 'Dog']):
        for path in sorted((data / 'PetImages' / name).glob('*.jpg')):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    with Image.open(path) as image:
                        image.convert('RGB').load()
                items.append((str(path.relative_to(data)), label))
            except (OSError, ValueError) as error:
                rejected.append({'path': str(path.relative_to(data)), 'error': str(error)})
    if len(items) < 24000:
        raise ValueError(f'Incomplete dataset: {len(items)} readable images')
    indices = torch.randperm(len(items), generator=torch.Generator().manual_seed(SEED)).tolist()
    split = int(0.8 * len(items))
    result = dict(seed=SEED, train=[items[i] for i in indices[:split]],
                  validation=[items[i] for i in indices[split:]], rejected=rejected)
    write_json(report_dir / 'split_full.json', result)
    return result


class PetDataset(Dataset):
    def __init__(self, data, items):
        self.data = Path(data)
        self.items = items
        # Exactly the preprocessing in the supplied assignment.
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        relative, label = self.items[index]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with Image.open(self.data / relative) as image:
                tensor = self.transform(image.convert('RGB'))
        return tensor, label


def build_model(variant, state):
    """Identical ImageNet weights and classifier initialization in every trial."""
    torch.manual_seed(SEED)
    model = resnet18(weights=None)
    model.load_state_dict(state)
    model.fc = nn.Linear(model.fc.in_features, 2)
    if variant == 'reflection':
        model.conv1.padding_mode = 'reflect'
    elif variant == 'replicate':
        model.conv1.padding_mode = 'replicate'
    elif variant == 'dilation2':
        model.layer4[1].conv2.dilation = (2, 2)
        model.layer4[1].conv2.padding = (2, 2)
    elif variant == 'kernel5':
        old = model.conv1
        new = nn.Conv2d(3,64,5,stride=2,padding=2,bias=False)
        with torch.no_grad():new.weight.copy_(old.weight[:,:,1:6,1:6])
        model.conv1 = new
    elif variant == 'stride1':
        block = model.layer2[0]
        block.conv1.stride = (1,1)
        block.downsample[0].stride = (1,1)
        block.stride = 1
    elif variant != 'baseline':
        raise ValueError(variant)
    # No freezing: all ResNet18 layers are optimized.
    assert all(p.requires_grad for p in model.parameters())
    return model


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()


def evaluate(model, loader, device):
    model.eval()
    total_loss = correct = total = 0
    predictions, truth = [], []
    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += nn.functional.cross_entropy(logits, y, reduction='sum').item()
            predicted = logits.argmax(1)
            correct += (predicted == y).sum().item()
            total += len(y)
            predictions.extend(predicted.cpu().tolist())
            truth.extend(y.cpu().tolist())
    synchronize(device)
    return dict(loss=total_loss/total, accuracy=correct/total,
                seconds=time.perf_counter()-start, predictions=predictions, truth=truth)


def run_variant(variant, data, split, report_dir, device, workers):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    state = torch.load(data / 'resnet18-f37072fd.pth', map_location='cpu', weights_only=True)
    model = build_model(variant, state).to(device)
    generator = torch.Generator().manual_seed(SEED)
    train = DataLoader(PetDataset(data, split['train']), batch_size=BATCH_SIZE,
                       shuffle=True, generator=generator, num_workers=workers,
                       persistent_workers=workers > 0)
    validation = DataLoader(PetDataset(data, split['validation']), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=workers, persistent_workers=workers > 0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    checkpoint_dir = data / 'lab10-checkpoints'; checkpoint_dir.mkdir(exist_ok=True)
    start_epoch = 0; history = []
    checkpoint_path = checkpoint_dir / f'{variant}.pth'
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history = saved['history'];start_epoch = len(history)
        generator.set_state(saved['generator'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'mps' and saved.get('mps_rng') is not None:
            torch.mps.set_rng_state(saved['mps_rng'])
    for epoch in range(start_epoch, EPOCHS):
        model.train(); loss_sum = correct = total = 0
        synchronize(device);start = time.perf_counter()
        for step, (x, y) in enumerate(train, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x);loss = nn.functional.cross_entropy(logits, y)
            loss.backward();optimizer.step()
            loss_sum += loss.item()*len(y)
            correct += (logits.argmax(1) == y).sum().item();total += len(y)
            if step % 25 == 0 or step == len(train):
                status = dict(variant=variant, epoch=epoch+1, epochs=EPOCHS,
                              step=step, steps=len(train), processed=total,
                              train_size=len(split['train']), loss=loss_sum/total,
                              accuracy=correct/total, seconds=time.perf_counter()-start)
                write_json(report_dir / 'progress.json', status)
                print(json.dumps(status), flush=True)
        synchronize(device);train_seconds = time.perf_counter()-start
        validation_result = evaluate(model, validation, device)
        row = dict(epoch=epoch+1, train_loss=loss_sum/total, train_acc=correct/total,
                   train_seconds=train_seconds, val_loss=validation_result['loss'],
                   val_acc=validation_result['accuracy'], val_seconds=validation_result['seconds'])
        history.append(row)
        torch.save(dict(model=model.cpu().state_dict(), optimizer=optimizer.state_dict(),
                        history=history, generator=generator.get_state(),
                        torch_rng=torch.get_rng_state(),
                        mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None), checkpoint_path)
        model.to(device)
        write_json(report_dir / f'{variant}.json', dict(variant=variant, history=history,
                   device=str(device), train_size=len(split['train']),
                   validation_size=len(split['validation']), batch_size=BATCH_SIZE,
                   epochs=EPOCHS, learning_rate=1e-4, all_layers_trainable=True,
                   val_predictions=validation_result['predictions'],
                   val_truth=validation_result['truth']))
        print('EPOCH_COMPLETE', variant, row, flush=True)
    del optimizer, model
    if device.type == 'mps':torch.mps.empty_cache()


def receptive_field(model):
    """Longest convolution path to layer4, before global average pooling."""
    field, jump = 1, 1
    layers=[model.conv1,model.maxpool]
    for stage in [model.layer1,model.layer2,model.layer3,model.layer4]:
        for block in stage:layers.extend([block.conv1,block.conv2])
    for layer in layers:
        kernel=layer.kernel_size[0] if isinstance(layer.kernel_size,tuple) else layer.kernel_size
        stride=layer.stride[0] if isinstance(layer.stride,tuple) else layer.stride
        dilation=layer.dilation[0] if isinstance(layer.dilation,tuple) else layer.dilation
        field+=(kernel-1)*dilation*jump
        jump*=stride
    return dict(receptive_field=field,feature_stride=jump)


def cpu_benchmark(data, report_dir, variants):
    """Same CPU input, warm-up, backward+optimizer and inference for each model."""
    torch.set_num_threads(8)
    state = torch.load(data / 'resnet18-f37072fd.pth', map_location='cpu', weights_only=True)
    torch.manual_seed(SEED)
    x = torch.randn(16, 3, 224, 224);y=torch.arange(16)%2
    results = {}
    for variant in variants:
        model = build_model(variant, state)
        saved = torch.load(data/'lab10-checkpoints'/f'{variant}.pth',map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        model.train();measurements=[]
        for step in range(5):
            start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(x),y).backward();optimizer.step()
            seconds=time.perf_counter()-start
            if step:measurements.append(seconds)
        model.eval();inference=[]
        with torch.inference_mode():
            for step in range(5):
                start=time.perf_counter();model(x);seconds=time.perf_counter()-start
                if step:inference.append(seconds)
        results[variant]=dict(**receptive_field(model),batch_size=16,threads=8,repeats=4,
                             train_step_median=float(np.median(measurements)),
                             inference_step_median=float(np.median(inference)))
    write_json(report_dir/'cpu_benchmark.json',results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2]/'.lab-data')
    parser.add_argument('--device',choices=['cpu','mps'],default='mps')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    device=torch.device(args.device)
    if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    torch.set_num_threads(4)
    report_dir=Path(__file__).resolve().parent/'results_full';report_dir.mkdir(exist_ok=True)
    split=prepare_split(args.data,report_dir)
    print('FULL_SPLIT',len(split['train']),len(split['validation']),'rejected',len(split['rejected']),flush=True)
    for variant in VARIANTS:
        run_variant(variant,args.data,split,report_dir,device,args.workers)
    cpu_benchmark(args.data,report_dir,VARIANTS)
    write_json(report_dir/'complete.json',dict(complete=True,variants=VARIANTS))

if __name__=='__main__':
    main()
