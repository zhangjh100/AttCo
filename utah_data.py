"""UTAH MICCAI 2018 left-atrium MRI: patient/lgemri.nrrd and laendo.nrrd."""
from collections import OrderedDict
from pathlib import Path
import csv
import hashlib
import json
import random
import numpy as np
import SimpleITK as sitk
from dataset import ACDCDataset

CLASS_NAMES = ('LA',)
SLICE_CACHE_VERSION = 1
SLICE_CACHE_DTYPE = np.dtype([('image', '<f4'), ('mask', 'u1')])


def slice_cache_path(directory, record, output_size, normalize, require_target):
    sources = []
    for key in ('image_path', 'mask_path') if require_target else ('image_path',):
        path = Path(record[key])
        stat = path.stat()
        sources.append((str(path), stat.st_size, stat.st_mtime_ns))
    settings = (SLICE_CACHE_VERSION, sources, tuple(output_size), normalize)
    digest = hashlib.sha256(json.dumps(settings).encode('utf-8')).hexdigest()
    return Path(directory) / f'{record["patient_id"]}-{digest[:24]}.npy'


def slice_cache_index_path(directory, output_size):
    height, width = output_size
    return Path(directory) / f'index-{height}x{width}.json'


def open_slice_cache(path, expected_shape):
    try:
        array = np.load(path, mmap_mode='r', allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot open UTAH2018 slice cache {path}. Run prepare_utah_slices.py for the current data and image size.') from exc
    if not isinstance(array, np.ndarray) or array.shape != expected_shape or array.dtype != SLICE_CACHE_DTYPE:
        raise ValueError(f'Invalid UTAH2018 slice cache {path}. Remove that file and rerun prepare_utah_slices.py.')
    return array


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
                 output_size=(224,224), normalize=True, cache_size=1, require_target=None, slice_cache=None):
        if mode not in ('train','val','test') or cache_size < 0:
            raise ValueError('Invalid mode or cache size')
        self.patients_ID = list(map(str, listPatients))
        if len(set(self.patients_ID)) != len(self.patients_ID):
            raise ValueError('Duplicate patient IDs')
        self.path_root = str(Path(path_root).expanduser().resolve()) if path_root is not None else None
        self.transforms, self.mode = transforms, mode
        self.output_size = None if output_size is None else tuple(output_size)
        if slice_cache is not None and self.output_size is None:
            raise ValueError('UTAH2018 slice cache requires an output image size')
        self.normalize, self.cache_size = normalize, cache_size
        self._slice_cache_paths = {}
        self.require_target = mode != 'test' if require_target is None else require_target
        self._cache, self.volumes, self.slice_index = OrderedDict(), {}, []
        if path_root is None:
            if slice_cache is None or not self.require_target:
                raise ValueError('Cache-only UTAH2018 loading requires a labelled slice cache')
            self._load_cache_index(slice_cache)
            return
        cases = discover_cases(path_root)
        for patient in self.patients_ID:
            if patient not in cases:
                raise FileNotFoundError(f'Missing UTAH2018 case {patient}')
            image_path, mask_path = cases[patient]
            if self.require_target and mask_path is None:
                raise FileNotFoundError(f'Missing Contours for {patient}; official test cases have no public labels')
            image = sitk.ImageFileReader()
            image.SetFileName(str(image_path))
            image.ReadImageInformation()
            if image.GetDimension() != 3:
                raise ValueError(f'Expected 3D UTAH2018 image: {patient}')
            record = dict(patient_id=patient, phase='LGE', frame_index=0,
                          image_path=str(image_path), mask_path=str(mask_path) if mask_path else '',
                          spacing=np.asarray(image.GetSpacing()), origin=np.asarray(image.GetOrigin()),
                          direction=np.asarray(image.GetDirection()), volume_shape=np.asarray(image.GetSize()[::-1]))
            if slice_cache is not None:
                path = slice_cache_path(slice_cache, record, self.output_size, normalize, self.require_target)
                expected_shape = (int(record['volume_shape'][0]), *self.output_size)
                open_slice_cache(path, expected_shape)
                self._slice_cache_paths[patient] = (path, expected_shape)
            self.volumes[patient] = record
            self.slice_index.extend((patient,z) for z in range(image.GetSize()[2]))

    def _load_cache_index(self, directory):
        index_path = slice_cache_index_path(directory, self.output_size)
        try:
            with index_path.open(encoding='utf-8') as handle:
                index = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(f'Cannot read {index_path}. Rerun prepare_utah_slices.py on the source machine and copy the complete cache.') from exc
        if (index.get('version'), index.get('image_size'), index.get('normalize')) != (
            SLICE_CACHE_VERSION, list(self.output_size), self.normalize
        ):
            raise ValueError(f'Incompatible UTAH2018 cache index: {index_path}')
        for patient in self.patients_ID:
            if patient not in index['cases']:
                raise ValueError(f'UTAH2018 cache index {index_path} is missing patient {patient}. Check the fold CSV.')
            case = index['cases'][patient]
            filename = case['file']
            if filename != Path(filename).name or not filename.endswith('.npy'):
                raise ValueError(f'Invalid cache filename in {index_path}: {filename}')
            record = {key: np.asarray(case[key]) for key in ('volume_shape', 'spacing', 'origin', 'direction')}
            record.update(patient_id=patient, phase='LGE', frame_index=0, image_path='', mask_path='')
            depth = int(record['volume_shape'][0])
            path = index_path.parent / filename
            shape = (depth, *self.output_size)
            open_slice_cache(path, shape)
            self._slice_cache_paths[patient] = (path, shape)
            self.volumes[patient] = record
            self.slice_index.extend((patient, z) for z in range(depth))

    def _read_slice(self, patient, z):
        if not self._slice_cache_paths:
            return super()._read_slice(patient, z)
        path, shape = self._slice_cache_paths[patient]
        volume = open_slice_cache(path, shape)
        indices = [max(0, z - 1), z, min(shape[0] - 1, z + 1)]
        stack = volume['image'][indices]
        target = volume['mask'][z].astype(np.int64) if self.require_target else None
        return stack, target, tuple(self.volumes[patient]['volume_shape'][-2:])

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
