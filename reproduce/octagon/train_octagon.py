"""Train SGGNet or a U-Net baseline on the OCTAGON FAZ dataset.

Usage (from the SGGNet_Code directory):
    python reproduce/octagon/train_octagon.py --model sggnet --seed 42
"""
import argparse
import csv
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from model.sggnet import SGGNet  # noqa: E402

INDEX = r'D:\OCTAGON\octagon_index.csv'
SPLIT_SEED = 2024
IMG_SIZE = 192


class OctagonDataset(Dataset):
    def __init__(self, rows, train=False):
        self.rows = rows
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r['image']).convert('L').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        msk = Image.open(r['mask']).convert('L').resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        x = np.array(img, dtype=np.float32) / 255.0
        y = (np.array(msk, dtype=np.float32) > 127).astype(np.float32)
        x = np.stack([x, x, x], axis=0)
        y = y[None]
        if self.train:
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy(); y = y[:, :, ::-1].copy()
            if random.random() < 0.5:
                x = x[:, ::-1, :].copy(); y = y[:, ::-1, :].copy()
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                x = np.rot90(x, k, axes=(1, 2)).copy(); y = np.rot90(y, k, axes=(1, 2)).copy()
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.e1 = block(in_ch, base); self.e2 = block(base, base * 2)
        self.e3 = block(base * 2, base * 4); self.e4 = block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.u4 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2); self.d4 = block(base * 8, base * 4)
        self.u3 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2); self.d3 = block(base * 4, base * 2)
        self.u2 = nn.ConvTranspose2d(base * 2, base, 2, 2); self.d2 = block(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.e1(x); x2 = self.e2(self.pool(x1)); x3 = self.e3(self.pool(x2)); x4 = self.e4(self.pool(x3))
        y = self.d4(torch.cat([self.u4(x4), x3], 1))
        y = self.d3(torch.cat([self.u3(y), x2], 1))
        y = self.d2(torch.cat([self.u2(y), x1], 1))
        return self.out(y)


FROM_LOGITS = True


class LogitWrapper(nn.Module):
    """SGGNet returns probabilities; convert them to logits for a stable loss."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        p = self.model(x).float().clamp(1e-3, 1 - 1e-3)
        return torch.logit(p)


class BCEDice(nn.Module):
    def forward(self, pred, target):
        with torch.autocast('cuda', enabled=False):
            pred = pred.float()
            target = target.float()
            if FROM_LOGITS:
                bce = F.binary_cross_entropy_with_logits(pred, target, pos_weight=torch.tensor(5.0, device=pred.device))
                p = torch.sigmoid(pred).view(-1)
            else:
                bce = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), target)
                p = pred.view(-1)
            t = target.view(-1)
            inter = (p * t).sum()
            dice = 1 - (2 * inter + 1) / (p.sum() + t.sum() + 1)
            return bce + dice


def boundary(mask):
    er = ndimage.binary_erosion(mask, np.ones((3, 3)), border_value=0)
    return mask & ~er


def hd_directed(pred, gt):
    pb, gb = boundary(pred), boundary(gt)
    if gb.sum() == 0:
        return float('nan')
    if pb.sum() == 0:
        return float(IMG_SIZE * 1.414)
    dt = ndimage.distance_transform_edt(~gb)
    return float(dt[pb].max())


def dice_jac(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    s = pred.sum() + gt.sum()
    dice = (2 * inter + 1e-6) / (s + 1e-6)
    jac = (inter + 1e-6) / (np.logical_or(pred, gt).sum() + 1e-6)
    return float(dice), float(jac)


def stratified_split(rows):
    rng = random.Random(SPLIT_SEED)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r['class'], r['fov']), []).append(i)
    test, val, train = [], [], []
    for g, idx in sorted(groups.items()):
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, int(round(n * 0.2)))
        n_val = max(1, int(round(n * 0.1)))
        test += idx[:n_test]
        val += idx[n_test:n_test + n_val]
        train += idx[n_test + n_val:]
    return [rows[i] for i in train], [rows[i] for i in val], [rows[i] for i in test]


def run_epoch(model, loader, opt, crit, device, train, scaler=None):
    model.train(train)
    tot_loss, tot_dice, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            with torch.autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(x)
                loss = crit(out, y)
            if train:
                opt.zero_grad()
                if torch.isfinite(loss):
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt); scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                else:
                    pass
        tot_loss += loss.item() * x.size(0)
        probs = torch.sigmoid(out) if FROM_LOGITS else out
        pred = (probs > 0.5).float()
        inter = (pred * y).sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-6) / (pred.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1e-6)
        tot_dice += dice.sum().item(); n += x.size(0)
    return tot_loss / n, tot_dice / n


def evaluate(model, rows, device):
    model.eval()
    ds = OctagonDataset(rows, train=False)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    out = []
    with torch.no_grad():
        for r, (x, y) in zip(rows, dl):
            o = model(x.to(device))
            pred = ((torch.sigmoid(o) if FROM_LOGITS else o) > 0.5)[0, 0].cpu().numpy()
            gt = y[0, 0].numpy() > 0.5
            d, j = dice_jac(pred, gt)
            out.append({'id': r['id'], 'fov': r['fov'], 'class': r['class'],
                        'dice': d, 'jaccard': j, 'hd': hd_directed(pred, gt)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['sggnet', 'unet'], required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--out', default=r'D:\OCTAGON\results')
    ap.add_argument('--img_size', type=int, default=192)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    global FROM_LOGITS, IMG_SIZE
    FROM_LOGITS = True
    IMG_SIZE = args.img_size
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    rows = list(csv.DictReader(open(INDEX, encoding='utf-8')))
    train, val, test = stratified_split(rows)
    if args.smoke:
        train, val, test = train[:8], val[:4], test[:4]
        args.epochs = 1
    print('split', len(train), len(val), len(test))

    os.makedirs(args.out, exist_ok=True)
    split_path = os.path.join(args.out, 'octagon_split.csv')
    if not os.path.exists(split_path):
        with open(split_path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh); w.writerow(['id', 'split'])
            for r in train: w.writerow([r['id'], 'train'])
            for r in val: w.writerow([r['id'], 'val'])
            for r in test: w.writerow([r['id'], 'test'])

    model = LogitWrapper(SGGNet(3, 1)) if args.model == 'sggnet' else UNet()
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    crit = BCEDice()
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

    tl = DataLoader(OctagonDataset(train, True), batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    vl = DataLoader(OctagonDataset(val, False), batch_size=args.batch, shuffle=False, num_workers=0)

    best, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        trl, trd = run_epoch(model, tl, opt, crit, device, True, scaler)
        val_loss, vd = run_epoch(model, vl, opt, crit, device, False, scaler)
        if vd > best:
            best = vd
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f'[{args.model} seed {args.seed}] ep {ep}/{args.epochs} train_loss {trl:.4f} train_dice {trd:.4f} val_dice {vd:.4f} best {best:.4f} ({time.time()-t0:.0f}s)')

    if best_state is not None:
        model.load_state_dict(best_state)
    res = evaluate(model, test, device)
    per_path = os.path.join(args.out, f'per_image_{args.model}_seed{args.seed}.csv')
    with open(per_path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['id', 'fov', 'class', 'dice', 'jaccard', 'hd'])
        w.writeheader(); w.writerows(res)

    arr = {k: np.array([r[k] for r in res], dtype=float) for k in ('dice', 'jaccard', 'hd')}
    print(json_line(args.model, args.seed, arr))
    with open(os.path.join(args.out, 'summary.csv'), 'a', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow([args.model, args.seed, len(res),
                    round(float(np.nanmean(arr['dice'])), 4), round(float(np.nanstd(arr['dice'])), 4),
                    round(float(np.nanmean(arr['jaccard'])), 4), round(float(np.nanstd(arr['jaccard'])), 4),
                    round(float(np.nanmean(arr['hd'])), 4), round(float(np.nanstd(arr['hd'])), 4)])
    torch.save({'model': model.state_dict(), 'args': vars(args)}, os.path.join(args.out, f'{args.model}_seed{args.seed}.pth'))


def json_line(model, seed, arr):
    return (f'RESULT {model} seed={seed} n={len(arr["dice"])} '
            f'dice={np.nanmean(arr["dice"]):.4f}+-{np.nanstd(arr["dice"]):.4f} '
            f'jaccard={np.nanmean(arr["jaccard"]):.4f}+-{np.nanstd(arr["jaccard"]):.4f} '
            f'hd={np.nanmean(arr["hd"]):.3f}+-{np.nanstd(arr["hd"]):.3f}')


if __name__ == '__main__':
    main()
