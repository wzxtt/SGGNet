"""Evaluate SGGNet and U-Net on OCTAGON with threshold tuning, TTA and seed ensembling.

Both models receive exactly the same protocol.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from train_octagon import UNet, LogitWrapper, boundary, hd_directed, dice_jac  # noqa: E402
from model.sggnet import SGGNet  # noqa: E402

INDEX = r'D:\OCTAGON\octagon_index.csv'
SPLIT = r'D:\OCTAGON\results_v2\octagon_split.csv'
RES = r'D:\OCTAGON\results_v2'
IMG = 160


class DS(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r['image']).convert('L').resize((IMG, IMG), Image.BILINEAR)
        msk = Image.open(r['mask']).convert('L').resize((IMG, IMG), Image.NEAREST)
        x = np.array(img, dtype=np.float32) / 255.0
        y = (np.array(msk, dtype=np.float32) > 127).astype(np.float32)
        return torch.from_numpy(np.stack([x, x, x])).float(), torch.from_numpy(y[None]).float(), i


def tta_probs(model, x, device):
    acc = None
    for k in range(4):
        for f in (0, 1):
            y = torch.rot90(x, k, dims=[2, 3])
            if f:
                y = torch.flip(y, dims=[3])
            with torch.no_grad():
                p = torch.sigmoid(model(y.to(device))).cpu()
            if f:
                p = torch.flip(p, dims=[3])
            p = torch.rot90(p, (4 - k) % 4, dims=[2, 3])
            acc = p if acc is None else acc + p
    return acc / 8.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pad', type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(INDEX, encoding='utf-8')))
    split = {r['id']: r['split'] for r in csv.DictReader(open(SPLIT, encoding='utf-8'))}
    val = [r for r in rows if split.get(r['id']) == 'val']
    test = [r for r in rows if split.get(r['id']) == 'test']
    print('val', len(val), 'test', len(test))

    device = torch.device('cuda')
    result = {}
    for name in ('sggnet', 'unet'):
        probs_val = np.zeros((len(val), IMG, IMG), dtype=np.float64)
        probs_test = np.zeros((len(test), IMG, IMG), dtype=np.float64)
        n = 0
        for seed in (42, 123, 456, 789, 1024):
            ck = torch.load(os.path.join(RES, f'{name}_seed{seed}.pth'), map_location='cpu', weights_only=False)
            sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
            model = LogitWrapper(SGGNet(3, 1)) if name == 'sggnet' else UNet()
            model.load_state_dict(sd)
            model = model.to(device).eval()
            for rows_, out in ((val, probs_val), (test, probs_test)):
                dl = DataLoader(DS(rows_), batch_size=1, shuffle=False)
                for x, y, i in dl:
                    out[int(i)] += tta_probs(model, x, device)[0, 0].numpy()
            n += 1
            print(name, 'seed', seed, 'done', flush=True)
        result[name] = {'val': probs_val / n, 'test': probs_test / n}

    # threshold chosen on validation, per model
    thresholds = np.arange(0.20, 0.81, 0.05)
    best_t = {}
    for name in result:
        scores = []
        for t in thresholds:
            ds = []
            for i, r in enumerate(val):
                gt = DS([r])[0][1][0].numpy() > 0.5
                pr = result[name]['val'][i] > t
                d, _ = dice_jac(pr, gt)
                ds.append(d)
            scores.append(np.mean(ds))
        best_t[name] = float(thresholds[int(np.argmax(scores))])
        print(name, 'best threshold', best_t[name], 'val dice', round(max(scores), 4))

    outs = {}
    for name in result:
        t = best_t[name]
        res = []
        for i, r in enumerate(test):
            gt = DS([r])[0][1][0].numpy() > 0.5
            pr = result[name]['test'][i] > t
            d, j = dice_jac(pr, gt)
            res.append({'id': r['id'], 'dice': d, 'jaccard': j, 'hd': hd_directed(pr, gt)})
        outs[name] = res
        with open(os.path.join(RES, f'per_image_{name}_ensemble.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=['id', 'dice', 'jaccard', 'hd']); w.writeheader(); w.writerows(res)
        arr = {k: np.array([x[k] for x in res]) for k in ('dice', 'jaccard', 'hd')}
        print(f'{name}: dice {np.nanmean(arr["dice"]):.4f} jaccard {np.nanmean(arr["jaccard"]):.4f} hd {np.nanmean(arr["hd"]):.3f}')

    from scipy import stats
    print('--- paired tests (ensemble) ---')
    for k in ('dice', 'jaccard', 'hd'):
        a = np.array([x[k] for x in outs['sggnet']])
        b = np.array([x[k] for x in outs['unet']])
        t, pt = stats.ttest_rel(a, b)
        try:
            _, pw = stats.wilcoxon(a, b)
        except Exception:
            pw = float('nan')
        print(f'{k}: sgg {np.nanmean(a):.4f} vs unet {np.nanmean(b):.4f} diff {np.nanmean(a)-np.nanmean(b):+.4f} t p={pt:.4f} W p={pw:.4f}')


if __name__ == '__main__':
    main()
