"""Extract native GT lesion presence and volumes without running inference."""
import argparse
import csv
from pathlib import Path

import numpy as np


def lesion_fields(labels, spacing, source):
    if labels.ndim != 3 or not np.isin(labels, [0, 1, 2, 3, 4]).all():
        raise ValueError('Expected a 3D EMIDEC mask with labels 0-4')
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Invalid physical voxel spacing')
    voxel_volume = float(np.prod(spacing))
    fields = {}
    for region, threshold in (('MI', 3), ('NR', 4)):
        count = np.count_nonzero(labels >= threshold)
        fields[f'{source}_{region}_present'] = int(count > 0)
        fields[f'{source}_{region}_mm3'] = count * voxel_volume
    return fields


def extract(root, output):
    import SimpleITK as sitk

    rows = {}
    for folder in sorted(root.rglob('Contours')):
        if not folder.is_dir():
            continue
        masks = [path for path in folder.iterdir() if path.name.endswith(('.nii', '.nii.gz'))]
        if not masks:
            continue
        patient = folder.parent.name
        if len(masks) != 1 or patient in rows:
            raise ValueError(f'Expected one mask per patient: {folder}')
        image = sitk.ReadImage(str(masks[0]))
        labels = sitk.GetArrayViewFromImage(image)
        if not np.any(labels >= 2):
            raise ValueError(f'Empty reference myocardium: {patient}')
        rows[patient] = dict(patient_id=patient, **lesion_fields(labels, image.GetSpacing(), 'GT'))
    if not rows:
        raise ValueError(f'No Case*/Contours NIfTI masks found under {root}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    print(f'{len(rows)} labelled patients: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, default=Path('presence.csv'))
    args = parser.parse_args()
    extract(args.root, args.output)
