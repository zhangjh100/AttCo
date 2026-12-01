import torch
import torch.nn as nn
from scipy import ndimage
import numpy as np


class DiceMetrics(nn.Module):
    """BraTS labels 0/1/2/3 (raw 4 remapped to 3); returns TC, ED, ET, WT.

    empty_score=0 preserves the original both-empty convention. Slice means
    are training diagnostics and are not equivalent to patient-volume Dice.
    """

    def __init__(self, empty_score=0.0, ignore_lb=255):
        super().__init__()
        self.empty_score, self.ignore_lb = empty_score, ignore_lb

    def dice(self, pred, target):
        pred, target = pred.flatten(1).float(), target.flatten(1).float()
        denom = pred.sum(1) + target.sum(1)
        score = 2 * (pred * target).sum(1) / denom.clamp_min(1)
        return torch.where(denom > 0, score, torch.full_like(score, self.empty_score)).mean()

    @torch.no_grad()
    def forward(self, logits, labels):
        if logits.ndim not in (4, 5) or logits.shape[1] != 4:
            raise ValueError('Expected four-class 2D or 3D logits')
        if labels.ndim == logits.ndim and labels.shape[1] == 1:
            labels = labels[:, 0]
        pred = logits.argmax(1)
        if labels.shape != pred.shape:
            raise ValueError('Center label shape must match predicted class map')
        labels = labels.to(pred.device)
        valid = labels != self.ignore_lb
        if ((labels[valid] < 0) | (labels[valid] > 3)).any():
            raise ValueError('Expected remapped BraTS labels 0,1,2,3')
        regions = (
            ((pred == 1) | (pred == 3), (labels == 1) | (labels == 3)),
            (pred == 2, labels == 2),
            (pred == 3, labels == 3),
            (pred > 0, labels > 0),
        )
        return tuple(self.dice(p & valid, t & valid) for p, t in regions)


class DiceMetric_v2(nn.Module):  ### for BraTS dataset
    def __init__(self):  # weight=None, size_average=True):
        super(DiceMetric_v2, self).__init__()
        self.smooth = 1e-12

    def dice(self, probs, labels):
        N = len(probs)
        m1 = probs.view(N, -1)
        m2 = labels.view(N, -1)

        intersection = (m1 * m2).sum(dim=1)
        score = (2.0 * intersection) / (m1.sum(dim=1) + m2.sum(dim=1) + self.smooth)
        return score.mean()

    @torch.no_grad()
    def forward(self, logits, labels):
        pred = logits.argmax(1)
        if labels.ndim == logits.ndim and labels.shape[1] == 1:
            labels = labels[:, 0]
        labels = labels.to(logits.device).long()
        if labels.shape != pred.shape:
            raise ValueError('Label shape mismatch')
        # Original metric includes background (micro Dice equals pixel accuracy).
        return (pred == labels).float().mean()


class DiceAccuracy_v1(nn.Module):
    def __init__(self, prob_mode=False):  # weight=None, size_average=True):
        super(DiceAccuracy_v1, self).__init__()
        self.prob_mode = prob_mode

    def forward(self, logits, labels):
        N = len(logits)
        if self.prob_mode:
            probs = logits
        else:
            probs = torch.sigmoid(logits)
        probs = (probs > 0.5).float()
        smooth = 1e-12

        m1 = probs.view(N, -1)
        m2 = labels.view(N, -1)

        intersection = (m1 * m2).sum(dim=1)
        score = (2.0 * intersection) / (m1.sum(dim=1) + m2.sum(dim=1) + smooth)

        return score.sum() / N


def numeric_score(logits, labels):
    """Computes scores:
    FP = False Positives
    FN = False Negatives
    TP = True Positives
    TN = True Negatives
    return: FP, FN, TP, TN"""
    probs = torch.sigmoid(logits)
    probs = (probs > 0.5).float()

    FP = ((probs == 1) & (labels == 0)).sum(dim=1)
    FN = ((probs == 0) & (labels == 1)).sum(dim=1)
    TP = ((probs == 1) & (labels == 1)).sum(dim=1)
    TN = ((probs == 0) & (labels == 0)).sum(dim=1)

    return FP, FN, TP, TN


class PrecisionandRecall(nn.Module):
    def __init__(self):
        super(PrecisionandRecall, self).__init__()

    def forward(self, logits, labels):
        N = len(logits)
        logits = logits.view(N, -1)
        labels = labels.view(N, -1)

        FP, FN, TP, TN = numeric_score(logits, labels)

        precision = TP / (TP + FP + 1e-12)
        recall = TP / (TP + FN + 1e-12)
        return precision.sum() / N, recall.sum() / N


class Recall(nn.Module):
    def __init__(self):
        super(Recall, self).__init__()

    def forward(self, logits, labels):
        N = len(logits)
        logits = logits.view(N, -1)
        labels = labels.view(N, -1)

        FP, FN, TP, TN = numeric_score(logits, labels)
        recall = TP / (TP + FN + 1e-12)

        return recall.sum() / N


class IouAccuracy_v1(nn.Module):
    def __init__(self):  # weight=None, size_average=True):
        super(IouAccuracy_v1, self).__init__()

    def forward(self, logits, labels):
        probs = torch.sigmoid(logits)
        probs = (probs > 0.5).float()
        smooth = 1e-12

        N = len(logits)

        m1 = probs.view(N, -1)
        m2 = labels.view(N, -1)

        intersection = (m1 * m2).sum(dim=1)
        union = m1.sum(dim=1) + m2.sum(dim=1) - (m1 * m2).sum(dim=1)
        score = intersection / (union + smooth)

        return score.sum() / N


def border_map(binary_img, neigh=None):
    """Axial-neighbor surface of a 2D or 3D binary mask."""
    mask = np.asarray(binary_img, dtype=bool)
    if mask.ndim not in (2, 3):
        raise ValueError('Expected a 2D or 3D binary mask')
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    return mask & ~ndimage.binary_erosion(mask, structure=structure, border_value=0)


def _directed_surface_distances(border_ref, border_seg, spacing):
    distance_ref = ndimage.distance_transform_edt(~border_ref, sampling=spacing)
    distance_seg = ndimage.distance_transform_edt(~border_seg, sampling=spacing)
    return distance_ref[border_seg], distance_seg[border_ref]


def border_distance(ref, seg, spacing=None):
    border_ref, border_seg = border_map(ref), border_map(seg)
    if border_ref.shape != border_seg.shape:
        raise ValueError('Masks must have the same shape')
    if not border_ref.any() or not border_seg.any():
        raise ValueError('Use Hausdorff_distance for empty-mask handling')
    a, b = _directed_surface_distances(border_ref, border_seg, spacing)
    seg_to_ref, ref_to_seg = np.zeros(border_seg.shape), np.zeros(border_ref.shape)
    seg_to_ref[border_seg], ref_to_seg[border_ref] = a, b
    return seg_to_ref, ref_to_seg


def surface_distance_metrics(ref, seg, spacing=None):
    """Return maximum HD, HD95 and ASSD from binary-mask surface voxels.

    HD95 is the larger of the two directed 95th percentiles (linear interpolation).
    ASSD weights each surface voxel equally across both directions.
    Spacing follows array axis order. Both empty: 0; one empty: infinity.
    """
    ref, seg = np.asarray(ref, dtype=bool), np.asarray(seg, dtype=bool)
    if ref.shape != seg.shape:
        raise ValueError('Masks must have the same shape')
    if spacing is not None:
        spacing = np.asarray(spacing, dtype=float)
        if spacing.shape != (ref.ndim,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError('spacing must contain one finite positive value per array axis')
    ref_present, seg_present = ref.any(), seg.any()
    if not ref_present or not seg_present:
        distance = float('inf') if ref_present or seg_present else 0.0
        return distance, distance, distance
    a, b = _directed_surface_distances(border_map(ref), border_map(seg), spacing)
    hd = float(max(a.max(), b.max()))
    hd95 = float(max(np.percentile(a, 95), np.percentile(b, 95)))
    assd = float((a.sum() + b.sum()) / (a.size + b.size))
    return hd, hd95, assd


def Hausdorff_distance(ref, seg, spacing=None):
    """Symmetric maximum surface distance in spacing units, or voxels by default."""
    return surface_distance_metrics(ref, seg, spacing)[0]


class ACDCDiceMetrics(DiceMetrics):
    """Mean per-slice Dice for RV=1, MYO=2, LV=3; both-empty scores 1."""
    def __init__(self, empty_score=1.0, ignore_lb=255, num_classes=4):
        super().__init__(empty_score=empty_score, ignore_lb=ignore_lb)
        self.num_classes = num_classes

    @torch.no_grad()
    def forward(self, logits, labels):
        if logits.ndim not in (4,5) or logits.shape[1] != self.num_classes:
            raise ValueError('Expected ACDC logits [B,4,H,W]')
        if labels.ndim == logits.ndim and labels.shape[1] == 1:
            labels = labels[:, 0]
        pred = logits.argmax(1)
        labels = labels.to(pred.device)
        if labels.shape != pred.shape:
            raise ValueError('Expected center labels [B,H,W]')
        valid = labels != self.ignore_lb
        return tuple(self.dice((pred == c) & valid, (labels == c) & valid)
                     for c in range(1, self.num_classes))


class ACDCVolumeDice:
    """Accumulate intersections/counts per patient-phase, independent of batch size.

    Both-empty structures score 1. Call once per slice, with all volume slices.
    Validation uses the resized grid; test.py evaluates on the original grid.
    """
    def __init__(self, num_classes=4):
        self.num_classes = num_classes
        self.counts = {}

    def update(self, pred, target, volume_ids):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        if pred.shape != target.shape or len(pred) != len(volume_ids):
            raise ValueError('Prediction/target/volume IDs mismatch')
        for p, t, key in zip(pred, target, volume_ids):
            counts = self.counts.setdefault(key, np.zeros((self.num_classes-1, 2), dtype=np.float64))
            for i, c in enumerate(range(1, self.num_classes)):
                pm, tm = p == c, t == c
                counts[i] += (2 * np.count_nonzero(pm & tm),
                              np.count_nonzero(pm) + np.count_nonzero(tm))

    def compute(self):
        if not self.counts:
            raise ValueError('No volumes evaluated')
        return np.stack([np.divide(v[:, 0], v[:, 1], out=np.ones(self.num_classes-1),
                                   where=v[:, 1] > 0) for v in self.counts.values()])
