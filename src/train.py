"""Step 3 - train a binary "lesion / no lesion" slice classifier.

Same data loaders and hyper-parameters for every backbone; mixed precision on.
The checkpoint with the best validation AUC is kept.

Examples:
  python src/train.py --model resnet18
  python src/train.py --model densenet121
  python src/train.py --model convnext_tiny
  python src/train.py --model resnet18 --channels 0 --tag flair   # single-sequence ablation
"""
import argparse
import json
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

import config as C
from data import SliceDataset, load_meta


def build_model(name, pretrained=True):
    # num_classes=1 -> a single logit, trained with BCE
    return timm.create_model({**C.MODELS, **C.EXTRA_MODELS}[name], pretrained=pretrained, num_classes=1)


@torch.no_grad()
def predict(model, loader, device):
    """Return (probabilities, labels) for a whole loader."""
    model.eval()
    ps, ys = [], []
    for x, y, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(x.to(device, non_blocking=True)).squeeze(1)
        ps.append(torch.sigmoid(logit.float()).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS) + list(C.EXTRA_MODELS))
    ap.add_argument("--channels", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--lr", type=float, default=C.LR)
    args = ap.parse_args()
    run = args.model + (f"_{args.tag}" if args.tag else "")

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = "cuda"
    torch.backends.cudnn.benchmark = True

    tr = SliceDataset(load_meta("train"), augment=True, channels=args.channels)
    va = SliceDataset(load_meta("val"), channels=args.channels)
    kw = dict(batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS, pin_memory=True, persistent_workers=True)
    tr_dl = DataLoader(tr, shuffle=True, drop_last=True, **kw)
    va_dl = DataLoader(va, shuffle=False, **kw)

    model = build_model(args.model).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,total_steps=args.epochs * len(tr_dl), pct_start=0.1)
    crit = nn.BCEWithLogitsLoss()

    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, _ in tr_dl:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            # bf16 autocast = mixed precision without needing a GradScaler
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x).squeeze(1).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        p, yv = predict(model, va_dl, device)
        auc = roc_auc_score(yv, p)
        history.append(dict(epoch=ep + 1, loss=tot / len(tr_dl), val_auc=auc, sec=time.time() - t0))
        flag = ""
        if auc > best:
            best = auc
            torch.save({"model": args.model, "channels": args.channels, "state_dict": model.state_dict(),
                        "epoch": ep + 1, "val_auc": auc}, C.CKPT_DIR / f"{run}.pt")
            flag = "  *best*"
        print(f"[{run}] epoch {ep+1:2d}  loss {tot/len(tr_dl):.4f}  val AUC {auc:.4f}  ({time.time()-t0:.0f}s){flag}", flush=True)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(dict(run=run, best_val_auc=best, history=history), open(C.RESULTS_DIR / f"train_{run}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
