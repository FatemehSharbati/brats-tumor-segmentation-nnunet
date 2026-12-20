"""BraTS label convention and region-wise Dice.

BraTS seg labels: 0 background, 1 necrotic/non-enhancing core,
2 edema, 4 enhancing tumor.
Regions: WT={1,2,4}, TC={1,4}, ET={4}.
"""
import argparse
from pathlib import Path

import numpy as np

REGIONS = {
    "WT": (1, 2, 4),
    "TC": (1, 4),
    "ET": (4,),
}

VALID_LABELS = (0, 1, 2, 4)


def _validate_labels(seg, name):
    invalid = [v for v in np.unique(np.asarray(seg))
               if v not in VALID_LABELS]
    if invalid:
        raise ValueError(
            f"{name} contains label(s) {invalid} outside the BraTS label "
            f"set {list(VALID_LABELS)} — region masks would silently treat "
            "them as background and inflate the Dice (e.g. a 5-channel "
            "argmax can emit label 3, which BraTS does not define)"
        )


def region_mask(seg, region):
    seg = np.asarray(seg)
    mask = np.zeros_like(seg, dtype=bool)
    for label in REGIONS[region]:
        mask |= seg == label
    return mask


def dice_score(pred, target):
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if pred.shape != target.shape:
        raise ValueError(
            f"shape mismatch: {pred.shape} vs {target.shape} — Dice needs "
            "identical shapes; without this check numpy would silently "
            "broadcast compatible shapes and return a wrong score"
        )
    inter = np.logical_and(pred, target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * inter / denom)


def brats_scores(pred_seg, target_seg):
    """Dice for WT, TC, ET. Returns dict."""
    _validate_labels(pred_seg, "prediction")
    _validate_labels(target_seg, "target")
    return {
        region: dice_score(region_mask(pred_seg, region), region_mask(target_seg, region))
        for region in REGIONS
    }


def evaluate_files(pred_paths, target_paths):
    """Evaluate paired NIfTI files. Returns list of (name, scores)."""
    import nibabel as nib
    pred_paths = [str(p) for p in pred_paths]
    target_paths = [str(p) for p in target_paths]
    if len(pred_paths) != len(target_paths):
        raise ValueError(
            f"prediction/target count mismatch: {len(pred_paths)} predictions "
            f"vs {len(target_paths)} targets — pairing would silently drop cases"
        )
    results = []
    for pp, tp in zip(pred_paths, target_paths):
        pred = np.asanyarray(nib.load(str(pp)).dataobj)
        target = np.asanyarray(nib.load(str(tp)).dataobj)
        if pred.shape != target.shape:
            raise ValueError(
                f"shape mismatch: {pp} {pred.shape} vs {tp} {target.shape}"
            )
        results.append((str(pp), brats_scores(pred, target)))
    return results


def print_report(results):
    if not results:
        print("no results to report")
        return
    regions = list(REGIONS)
    print(f"{'case':40s}" + "".join(f"{r:>10s}" for r in regions))
    agg = {r: [] for r in regions}
    for name, scores in results:
        print(f"{name[-40:]:40s}" + "".join(f"{scores[r]:10.3f}" for r in regions))
        for r in regions:
            agg[r].append(scores[r])
    print(f"{'mean':40s}" + "".join(f"{np.mean(agg[r]):10.3f}" for r in regions))


def _nifti_files(directory):
    d = Path(directory)
    return sorted(p for p in d.iterdir()
                  if p.is_file() and (p.name.endswith(".nii.gz")
                                      or p.name.endswith(".nii")))


def main(argv=None):
    """Score a folder of predicted segmentations against ground truth.

    Predictions and targets are paired by filename; a prediction without
    a matching target fails loudly instead of being silently skipped.
    """
    ap = argparse.ArgumentParser(
        description="Score BraTS predictions vs ground truth (WT/TC/ET Dice)")
    ap.add_argument("--pred-dir", required=True,
                    help="directory of predicted segmentations")
    ap.add_argument("--target-dir", required=True,
                    help="directory of ground-truth segmentations")
    args = ap.parse_args(argv)

    pred_files = _nifti_files(args.pred_dir)
    if not pred_files:
        raise SystemExit(f"no NIfTI files found in {args.pred_dir}")
    target_files = []
    for p in pred_files:
        t = Path(args.target_dir) / p.name
        if not t.exists():
            raise SystemExit(
                f"no matching target for {p.name} in {args.target_dir}")
        target_files.append(t)
    print_report(evaluate_files(pred_files, target_files))


if __name__ == "__main__":
    main()
