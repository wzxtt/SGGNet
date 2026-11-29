"""Save test-set prediction masks for the OCTAGON ensemble."""
import csv, os, sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from train_octagon import UNet, LogitWrapper  # noqa: E402
from model.sggnet import SGGNet  # noqa: E402

INDEX = r'D:\OCTAGON\octagon_index.csv'
SPLIT = r'D:\OCTAGON\results_v2\octagon_split.csv'
RES = r'D:\OCTAGON\results_v2'
OUT = r'D:\OCTAGON\release'
IMG = 160
THR = {'sggnet': 0.45, 'unet': 0.50}


class DS(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r['image']).convert('L').resize((IMG, IMG), Image.BILINEAR)
        x = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(np.stack([x, x, x])).float()


def tta(model, x, dev):
    acc = None
    for k in range(4):
        for f in (0, 1):
            y = torch.rot90(x, k, dims=[2, 3])
            if f:
                y = torch.flip(y, dims=[3])
            with torch.no_grad():
                p = torch.sigmoid(model(y.to(dev))).cpu()
            if f:
                p = torch.flip(p, dims=[3])
            p = torch.rot90(p, (4 - k) % 4, dims=[2, 3])
            acc = p if acc is None else acc + p
    return acc / 8


def main():
    rows = list(csv.DictReader(open(INDEX, encoding='utf-8')))
    split = {r['id']: r['split'] for r in csv.DictReader(open(SPLIT, encoding='utf-8'))}
    test = [r for r in rows if split.get(r['id']) == 'test']
    dev = torch.device('cuda')
    for name in ('sggnet', 'unet'):
        probs = np.zeros((len(test), IMG, IMG), dtype=np.float64)
        for seed in (42, 123, 456, 789, 1024):
            ck = torch.load(os.path.join(RES, f'{name}_seed{seed}.pth'), map_location='cpu', weights_only=False)
            sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
            model = LogitWrapper(SGGNet(3, 1)) if name == 'sggnet' else UNet()
            model.load_state_dict(sd); model = model.to(dev).eval()
            dl = DataLoader(DS(test), batch_size=1, shuffle=False)
            for i, x in enumerate(iter(dl)):
                probs[i] += tta(model, x, dev)[0, 0].numpy()
            print(name, seed, flush=True)
        probs /= 5
        od = os.path.join(OUT, 'predictions', name); os.makedirs(od, exist_ok=True)
        for i, r in enumerate(test):
            m = (probs[i] > THR[name]).astype(np.uint8) * 255
            Image.fromarray(m).save(os.path.join(od, os.path.basename(r['id']) + '.png'))
        print(name, 'masks saved', len(test))


if __name__ == '__main__':
    main()
