"""Ablation on OCTA-500 FAZ labels with the three-layer input used in the paper.

Input: OCT(FULL) + OCT(ILM_OPL) + OCT(OPL_BM), native resolution (3M 304, 6M 400).
Protocol follows the manuscript: Adam lr 1e-3, wd 1e-4, batch 2, 100 epochs,
BCE + Dice loss, flips/90-degree rotation with probability 0.2.
"""
import argparse, csv, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from model.sggnet import SGGNet  # noqa: E402

INDEX = r'D:\OCTA500_FAZ\octa500_faz_index_3ch.csv'
OUT = r'D:\OCTA500_FAZ\ablation3_results'
IMG = {'3M': 304, '6M': 400}

VARIANTS = {
    'baseline': dict(use_dscg=False, use_grfb=False, use_v2=False, revised_norm=False, use_avgpool=False),
    'avgpool': dict(use_dscg=False, use_grfb=False, use_v2=False, revised_norm=False, use_avgpool=True),
    'swinv2': dict(use_dscg=False, use_grfb=False, use_v2=True, revised_norm=False, use_avgpool=False),
    'revnorm': dict(use_dscg=False, use_grfb=False, use_v2=True, revised_norm=True, use_avgpool=False),
    'grfb': dict(use_dscg=False, use_grfb=True, use_v2=False, revised_norm=False, use_avgpool=False),
    'dscg': dict(use_dscg=True, use_grfb=False, use_v2=False, revised_norm=False, use_avgpool=False),
    'full': dict(use_dscg=True, use_grfb=True, use_v2=True, revised_norm=True, use_avgpool=True),
}


class DS(Dataset):
    def __init__(self, rows, size, train=False):
        self.rows = rows; self.train = train; self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        chans = []
        for k in ('c0', 'c1', 'c2'):
            im = Image.open(r[k]).convert('L').resize((self.size, self.size), Image.BILINEAR)
            chans.append(np.array(im, dtype=np.float32) / 255.0)
        x = np.stack(chans, 0)
        mk = Image.open(r['mask']).convert('L').resize((self.size, self.size), Image.NEAREST)
        y = (np.array(mk, dtype=np.float32) > 127).astype(np.float32)[None]
        if self.train:
            if random.random() < 0.2:
                x = x[:, :, ::-1].copy(); y = y[:, :, ::-1].copy()
            if random.random() < 0.2:
                x = x[:, ::-1, :].copy(); y = y[:, ::-1, :].copy()
            if random.random() < 0.2:
                k = random.choice([1, 2, 3])
                x = np.rot90(x, k, (1, 2)).copy(); y = np.rot90(y, k, (1, 2)).copy()
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def boundary(m):
    return m & ~ndimage.binary_erosion(m, np.ones((3, 3)), border_value=0)


def hd(pred, gt):
    pb, gb = boundary(pred), boundary(gt)
    if gb.sum() == 0: return float('nan')
    if pb.sum() == 0: return float(IMG_MAX * 1.414)
    return float(ndimage.distance_transform_edt(~gb)[pb].max())


def dice_jac(p, g):
    inter = np.logical_and(p, g).sum()
    return ((2 * inter + 1e-6) / (p.sum() + g.sum() + 1e-6),
            (inter + 1e-6) / (np.logical_or(p, g).sum() + 1e-6))


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits).view(-1); t = y.view(-1)
    inter = (p * t).sum()
    return bce + 1 - (2 * inter + 1) / (p.sum() + t.sum() + 1)


def epoch(model, dl, opt, dev, train, scaler):
    model.train(train); tot, n = 0.0, 0
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        with torch.set_grad_enabled(train):
            with torch.autocast('cuda'):
                out = model(x, return_logits=True)
                loss = loss_fn(out, y)
            if train and torch.isfinite(loss):
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
        tot += loss.item() * x.size(0); n += x.size(0)
    return tot / n


def evaluate(model, rows, size, dev):
    model.eval(); out = []
    for r in rows:
        x, y = DS([r], size)[0]
        with torch.no_grad():
            logits = model(x[None].to(dev), return_logits=True)
            pr = (torch.sigmoid(logits) > 0.5)[0, 0].cpu().numpy()
        gt = y[0].numpy() > 0.5
        d, j = dice_jac(pr, gt)
        out.append({'id': r['id'], 'dice': d, 'jaccard': j, 'hd': hd(pr, gt)})
    return out


def main():
    global IMG_MAX
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=list(VARIANTS), required=True)
    ap.add_argument('--fov', choices=['3M', '6M'], required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device('cuda')
    size = IMG[a.fov]; IMG_MAX = size
    rows = [r for r in csv.DictReader(open(INDEX, encoding='utf-8')) if r['fov'] == a.fov]
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'val']
    te = [r for r in rows if r['split'] == 'test']
    if a.smoke:
        tr, va, te, a.epochs = tr[:8], va[:4], te[:4], 1
    print(a.variant, a.fov, 'size', size, 'split', len(tr), len(va), len(te), flush=True)

    model = SGGNet(3, 1, **VARIANTS[a.variant]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    tl = DataLoader(DS(tr, size, True), batch_size=a.batch, shuffle=True, num_workers=4,
                    drop_last=True, persistent_workers=True)
    vl = DataLoader(DS(va, size), batch_size=a.batch, shuffle=False, num_workers=2)
    best, state, best_ep = -1, None, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        trl = epoch(model, tl, opt, dev, True, scaler)
        model.eval(); dv = []
        with torch.no_grad():
            for x, y in vl:
                out = model(x.to(dev), return_logits=True)
                pr = (torch.sigmoid(out) > 0.5).float()
                inter = (pr * y.to(dev)).sum(dim=(1, 2, 3))
                dv.append(((2 * inter + 1e-6) / (pr.sum(dim=(1, 2, 3)) + y.to(dev).sum(dim=(1, 2, 3)) + 1e-6)).mean().item())
        vd = float(np.mean(dv))
        if vd > best:
            best = vd; best_ep = ep
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f'  ep {ep}/{a.epochs} loss {trl:.4f} val_dice {vd:.4f} best {best:.4f}@{best_ep} ({time.time()-t0:.0f}s)', flush=True)
    if state: model.load_state_dict(state)
    res = evaluate(model, te, size, dev)
    os.makedirs(OUT, exist_ok=True)
    tag = f'{a.variant}_{a.fov}_seed{a.seed}'
    with open(os.path.join(OUT, f'per_image_{tag}.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['id', 'dice', 'jaccard', 'hd']); w.writeheader(); w.writerows(res)
    arr = {k: np.array([r[k] for r in res]) for k in ('dice', 'jaccard', 'hd')}
    with open(os.path.join(OUT, 'summary.csv'), 'a', newline='', encoding='utf-8') as fh:
        csv.writer(fh).writerow([a.variant, a.fov, a.seed, best_ep, len(res),
                                 round(float(np.nanmean(arr['dice'])), 4), round(float(np.nanstd(arr['dice'])), 4),
                                 round(float(np.nanmean(arr['jaccard'])), 4), round(float(np.nanstd(arr['jaccard'])), 4),
                                 round(float(np.nanmean(arr['hd'])), 3), round(float(np.nanstd(arr['hd'])), 3)])
    print('RESULT', a.variant, a.fov, a.seed, 'ep', best_ep,
          'dice', round(float(np.nanmean(arr['dice'])), 4),
          'jac', round(float(np.nanmean(arr['jaccard'])), 4),
          'hd', round(float(np.nanmean(arr['hd'])), 3), flush=True)


if __name__ == '__main__':
    main()
