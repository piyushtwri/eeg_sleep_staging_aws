"""Train the LightGBM baseline on hand-crafted features and evaluate on test subjects."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np

from .config import MODELS_DIR, REPORTS_DIR, SEED, STAGES
from .dataset import load_processed, save_split, subject_split
from .evaluate import compute_metrics, plot_confusion, save_metrics
from .features import recording_features


def build(recs, subjects):
    xs, ys, names = [], [], None
    for r in recs:
        if r["subject"] in subjects:
            f, names = recording_features(r["x"])
            xs.append(f)
            ys.append(r["y"])
    return np.vstack(xs), np.concatenate(ys), names


def main() -> None:
    recs = load_processed()
    split = subject_split([r["subject"] for r in recs])
    save_split(split)
    print(f"subjects train/val/test: {len(split.train)}/{len(split.val)}/{len(split.test)}")

    x_tr, y_tr, names = build(recs, set(split.train))
    x_va, y_va, _ = build(recs, set(split.val))
    x_te, y_te, _ = build(recs, set(split.test))
    print(f"epochs train/val/test: {len(y_tr)}/{len(y_va)}/{len(y_te)}, {len(names)} features")

    model = lgb.LGBMClassifier(
        objective="multiclass",
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        class_weight="balanced",
        random_state=SEED,
        verbose=-1,
    )
    model.fit(
        x_tr, y_tr,
        eval_X=(x_va,),
        eval_y=(y_va,),
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)],
    )

    val_metrics = compute_metrics(y_va, model.predict(x_va))
    test_metrics = compute_metrics(y_te, model.predict(x_te))
    test_metrics["best_iteration"] = int(model.best_iteration_)
    test_metrics["val_cohen_kappa"] = val_metrics["cohen_kappa"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(MODELS_DIR / "lgbm.txt")
    (MODELS_DIR / "lgbm_features.json").write_text(json.dumps(names))

    save_metrics(test_metrics, REPORTS_DIR / "lgbm_test_metrics.json")
    plot_confusion(test_metrics["confusion_matrix"],
                   f"LightGBM, held-out subjects (kappa={test_metrics['cohen_kappa']:.3f})",
                   REPORTS_DIR / "lgbm_confusion.png")

    print(f"TEST accuracy={test_metrics['accuracy']:.4f} "
          f"kappa={test_metrics['cohen_kappa']:.4f} macroF1={test_metrics['macro_f1']:.4f}")
    print("per-class F1:", {s: round(v, 4) for s, v in test_metrics["per_class_f1"].items()})
    print("val kappa:", round(val_metrics["cohen_kappa"], 4))
    assert list(test_metrics["per_class_f1"]) == STAGES


if __name__ == "__main__":
    main()
