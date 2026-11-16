"""UTAH MICCAI 2018 left-atrium MRI: patient/lgemri.nrrd and laendo.nrrd."""
from collections import OrderedDict
from pathlib import Path
import csv
import random
import numpy as np
import SimpleITK as sitk
from dataset import ACDCDataset

CLASS_NAMES = ('LA',)

def discover_cases(root):
    root = Path(root).expanduser().resolve()
    cases = {}
    for image in sorted(root.rglob('lgemri.nrrd')):
        patient = image.parent.name
        if patient in cases:
            raise ValueError(f'Duplicate UTAH2018 patient: {patient}')
        mask = image.parent / 'laendo.nrrd'
        cases[patient] = (image, mask if mask.is_file() else None)
    if not cases:
        raise FileNotFoundError(f'No patient/lgemri.nrrd files found under {root}')
    return cases


def ensure_folds(root, path, seed=100):
    path = Path(path)
    if path.is_file():
        return
    cases = discover_cases(root)
    patients = sorted(p for p, (_, mask) in cases.items() if mask is not None)
    if len(patients) < 5:
        raise ValueError('At least five labelled UTAH2018 cases are required for five-fold evaluation')
    shuffled = patients.copy()
    random.Random(seed).shuffle(shuffled)
    assignments = {patient: index % 5 for index, patient in enumerate(shuffled)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['ID'] + [f'Fold_{i}' for i in range(5)])
        writer.writerows([p] + [int(assignments[p] != i) for i in range(5)] for p in patients)

class UTAH2018Dataset(ACDCDataset):
    num_classes = 2
    def __init__(self, path_root, listPatients, transforms=None, mode='train',
                 output_size=(224,224), normalize=True, cache_size=1, require_target=None):
        if mode not in ('train','val','test') or cache_size < 0:
            raise ValueError('Invalid mode or cache size')
        self.patients_ID = list(map(str, listPatients))
        if len(set(self.patients_ID)) != len(self.patients_ID):
            raise ValueError('Duplicate patient IDs')
        self.path_root = str(Path(path_root).expanduser().resolve())
        self.transforms, self.mode = transforms, mode
        self.output_size = None if output_size is None else tuple(output_size)
        self.normalize, self.cache_size = normalize, cache_size
        self.require_target = mode != 'test' if require_target is None else require_target
        self._cache, self.volumes, self.slice_index = OrderedDict(), {}, []
        cases = discover_cases(path_root)
        for patient in self.patients_ID:
            if patient not in cases:
                raise FileNotFoundError(f'Missing UTAH2018 case {patient}')
            image_path, mask_path = cases[patient]
            if self.require_target and mask_path is None:
                raise FileNotFoundError(f'Missing Contours for {patient}; official test cases have no public labels')
            image = sitk.ReadImage(str(image_path))
            if image.GetDimension() != 3:
                raise ValueError(f'Expected 3D UTAH2018 image: {patient}')
            record = dict(patient_id=patient, phase='LGE', frame_index=0,
                          image_path=str(image_path), mask_path=str(mask_path) if mask_path else '',
                          spacing=np.asarray(image.GetSpacing()), origin=np.asarray(image.GetOrigin()),
                          direction=np.asarray(image.GetDirection()), volume_shape=np.asarray(image.GetSize()[::-1]))
            self.volumes[patient] = record
            self.slice_index.extend((patient,z) for z in range(image.GetSize()[2]))

    def _region_masks(self, target):
        return {name.lower(): (target == i).unsqueeze(0).float() for i,name in enumerate(CLASS_NAMES,1)}

    def _load_volume(self, volume_id):
        if volume_id in self._cache:
            self._cache.move_to_end(volume_id)
            return self._cache[volume_id]
        record = self.volumes[volume_id]
        image_itk = sitk.ReadImage(record['image_path'])
        image = sitk.GetArrayFromImage(image_itk).astype(np.float32)
        if not np.isfinite(image).all():
            raise ValueError(f'Nonfinite image: {volume_id}')
        if self.normalize:
            foreground = image != 0
            if foreground.any():
                values = image[foreground]
                image[foreground] = (values - values.mean()) / max(float(values.std()), 1e-6)
        mask = None
        if self.require_target:
            mask_itk = sitk.ReadImage(record['mask_path'])
            for getter in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'):
                if not np.allclose(getattr(image_itk, getter)(), getattr(mask_itk, getter)()):
                    raise ValueError(f'Image/mask geometry mismatch: {volume_id}')
            raw = sitk.GetArrayFromImage(mask_itk)
            if not np.isin(raw, (0, 1, 255)).all():
                raise ValueError(f'Expected binary LA labels 0/1 or 0/255: {volume_id}')
            mask = (raw > 0).astype(np.int64)
        result = image, mask
        if self.cache_size:
            self._cache[volume_id] = result
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate patient-level UTAH2018 five-fold CSV')
    parser.add_argument('--path_image', required=True, help='Root containing patient/lgemri.nrrd and laendo.nrrd')
    parser.add_argument('--csv_path', default='UTAH2018_Training_5folds.csv')
    parser.add_argument('--seed', type=int, default=100)
    args = parser.parse_args()
    if Path(args.csv_path).exists():
        parser.error(f'Output already exists: {args.csv_path}')
    ensure_folds(args.path_image, args.csv_path, seed=args.seed)
    print(f'Created {args.csv_path} (seed={args.seed})')
