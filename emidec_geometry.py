"""EMIDEC case discovery and physical ROI operations for CPU preprocessing."""
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROI_SIZE = (112, 112)


def roi_reference(image):
    """Build a centered 1 mm grid on the original slice planes."""
    nx, ny, nz = image.GetSize()
    sx, sy, sz = image.GetSpacing()
    width, height = ROI_SIZE
    offset = ((nx - 1) * sx / 2 - (width - 1) / 2,
              (ny - 1) * sy / 2 - (height - 1) / 2, 0.0)
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    origin = np.asarray(image.GetOrigin()) + direction @ offset
    roi = sitk.Image([width, height, nz], sitk.sitkFloat32)
    roi.SetOrigin(origin.tolist())
    roi.SetSpacing((1.0, 1.0, sz))
    roi.SetDirection(image.GetDirection())
    return roi


def resample_roi(image, mask=None):
    roi = roi_reference(image)
    identity = sitk.Transform(3, sitk.sitkIdentity)
    image = sitk.Resample(image, roi, identity, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    if mask is not None:
        mask = sitk.Resample(mask, roi, identity, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return image, mask


def restore_roi_prediction(prediction, reference):
    """Map a stacked ZYX ROI label volume to the original MRI grid."""
    roi = roi_reference(reference)
    labels = sitk.GetImageFromArray(prediction)
    labels.CopyInformation(roi)
    return sitk.Resample(labels, reference, sitk.Transform(3, sitk.sitkIdentity),
                         sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

def discover_cases(root):
    root = Path(root).expanduser().resolve()
    cases = {}
    for images in root.rglob('Images'):
        if not images.is_dir():
            continue
        patient = images.parent.name
        files = sorted(p for p in images.iterdir() if p.name.endswith(('.nii', '.nii.gz')))
        if len(files) != 1:
            raise ValueError(f'Expected one NIfTI image in {images}')
        image = files[0]
        masks = [images.parent/'Contours'/image.name]
        masks += [p for p in (images.parent/'Contours').glob('*.nii*') if p not in masks]
        masks = [p for p in masks if p.is_file()]
        if len(masks) > 1 or patient in cases:
            raise ValueError(f'Ambiguous EMIDEC case: {patient}')
        cases[patient] = (image, masks[0] if masks else None)
    if not cases:
        raise FileNotFoundError(f'No EMIDEC Case*/Images/*.nii[.gz] found under {root}')
    return cases

