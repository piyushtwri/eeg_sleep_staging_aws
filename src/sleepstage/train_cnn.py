"""Train the 1D-CNN on the same subject-wise split as the LightGBM baseline."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from .cnn import WINDOW, build_model, normalise_recording, windows
from .config import MODELS_DIR, REPORTS_DIR, SEED
from .dataset import load_processed, subject_split
from .evaluate import compute_metrics, plot_confusion, save_metrics


def stack(recs, subjects):
    xs, ys = [], []
    for r in recs:
        if r["subject"] in subjects:
            xs.append(windows(normalise_recording(r["x"])))
            ys.append(r["y"])
    return np.concatenate(xs), np.concatenate(ys)


@torch.no_grad()
def predict(model, x, batch=1024):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(model(torch.from_numpy(x[i : i + batch])).argmax(1).numpy())
    return np.concatenate(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args(argv)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(max(torch.get_num_threads(), 1))

    recs = load_processed()
    split = subject_split([r["subject"] for r in recs])  # identical to the LightGBM split
    x_tr, y_tr = stack(recs, set(split.train))
    x_va, y_va = stack(recs, set(split.val))
    x_te, y_te = stack(recs, set(split.test))
    print(f"windows train/val/test: {len(y_tr)}/{len(y_va)}/{len(y_te)}")

    model = build_model()
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    counts = np.bincount(y_tr, minlength=5)
    weights = torch.tensor(len(y_tr) / (5 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_kappa, best_state, bad, history = -1.0, None, 0, []
    rng = np.random.default_rng(SEED)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(y_tr))
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i : i + args.batch]
            xb = torch.from_numpy(x_tr[idx])
            yb = torch.from_numpy(y_tr[idx])
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val = compute_metrics(y_va, predict(model, x_va))
        history.append({"epoch": epoch, "train_loss": total / len(order),
                        "val_kappa": val["cohen_kappa"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {epoch}: loss={total / len(order):.4f} "
              f"val_kappa={val['cohen_kappa']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val["cohen_kappa"] > best_kappa:
            best_kappa, bad = val["cohen_kappa"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    test = compute_metrics(y_te, predict(model, x_te))
    test["val_cohen_kappa"] = best_kappa
    test["history"] = history

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "cnn.pt")
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, WINDOW), MODELS_DIR / "cnn.onnx",
                      input_names=["eeg"], output_names=["logits"],
                      dynamic_axes={"eeg": {0: "batch"}, "logits": {0: "batch"}},
                      dynamo=False)

    save_metrics(test, REPORTS_DIR / "cnn_test_metrics.json")
    plot_confusion(test["confusion_matrix"],
                   f"1D-CNN, held-out subjects (kappa={test['cohen_kappa']:.3f})",
                   REPORTS_DIR / "cnn_confusion.png")
    print(f"TEST accuracy={test['accuracy']:.4f} kappa={test['cohen_kappa']:.4f} "
          f"macroF1={test['macro_f1']:.4f}")
    print("per-class F1:", {s: round(v, 4) for s, v in test["per_class_f1"].items()})
    print(json.dumps({"best_val_kappa": best_kappa}))


if __name__ == "__main__":
    main()
