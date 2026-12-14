"""Evaluate registered ACDC models on held-out patients and save original-geometry volumes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F
from tqdm import tqdm
import dataset
from comparison_data import build_dataset
from mnm_data import DATASETS, PROJECT_ROOT, read_phase_image
import transforms
import metrics
from main import MODEL_REGISTRY, WAVE_MODELS, build_model, validate_model_config



def emidec_metrics(prediction, target, spacing):
    from extract_emidec_presence import lesion_fields

    if prediction.shape != target.shape or target.ndim != 3:
        raise ValueError('EMIDEC requires matching 3D masks')
    myocardium_size = np.count_nonzero(target >= 2)
    if not myocardium_size:
        raise ValueError('EMIDEC reference myocardium is empty')
    fields = {}
    for region, threshold in (('MYO', 2), ('MI', 3), ('NR', 4)):
        predicted = prediction >= threshold
        actual = target >= threshold
        pred_size = np.count_nonzero(predicted)
        ref_size = np.count_nonzero(actual)
        total = pred_size + ref_size
        difference = abs(pred_size - ref_size)
        fields[f'Dice_{region}'] = 2 * np.count_nonzero(predicted & actual) / total if total else 1.0
        if region == 'MYO':
            fields['HD_MYO_mm'] = metrics.Hausdorff_distance(actual, predicted, spacing)
        fields[f'VolDiff_{region}_mm3'] = round(difference * np.prod(spacing), 2)
        if region != 'MYO':
            fields[f'VolDiffRatio_{region}_pct'] = 100 * difference / myocardium_size
    fields.update(lesion_fields(target, spacing, 'GT'))
    fields.update(lesion_fields(prediction, spacing, 'Pred'))
    return fields


def patient_results_table(volume_results):
    if set(volume_results["phase"]) == {"LGE"}:
        if volume_results.duplicated(["model", "fold", "checkpoint", "patient_id"]).any():
            raise ValueError("Duplicate EMIDEC patient")
        return volume_results.drop(columns=["volume_id", "phase"]).copy()
    """One independent patient per row; retain ED/ES and their arithmetic means.

    Dice values are original-grid 3D scores on [0,1]. Reject missing/duplicate
    phases to avoid silently averaging different numbers of observations.
    """
    keys = ['model', 'fold', 'checkpoint', 'patient_id']
    metric_columns = [c for c in volume_results.columns if c.startswith(('Dice_', 'HD_', 'HD95_', 'ASSD_'))]
    if volume_results.empty:
        raise ValueError('No volume results to summarize')
    if not volume_results['phase'].isin(['ED', 'ES']).all():
        raise ValueError('Expected ED and ES phases')
    if volume_results.duplicated(keys + ['phase']).any():
        raise ValueError('Duplicate patient-phase result')
    rows = []
    for identifiers, group in volume_results.groupby(keys, sort=True):
        if set(group['phase']) != {'ED', 'ES'}:
            raise ValueError('Missing ED/ES result for patient {}'.format(identifiers[-1]))
        row = dict(zip(keys, identifiers))
        phases = group.set_index('phase')
        for phase in ('ED', 'ES'):
            for column in metric_columns:
                row['{}_{}'.format(column, phase)] = float(phases.loc[phase, column])
        for column in metric_columns:
            row[column] = (row[column + '_ED'] + row[column + '_ES']) / 2
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='ACDC native 2D / 2.5D / 3D evaluation')
    parser.add_argument('--path_image', required=True)
    parser.add_argument('--pretrained', required=True)
    parser.add_argument('--modelname', choices=tuple(MODEL_REGISTRY), default='Wave',
                        help='Must match the architecture used for training')
    parser.add_argument('--csv_path', default=None)
    parser.add_argument('--dataname', choices=tuple(DATASETS), default='ACDC')
    parser.add_argument('--metadata_path', default=None)
    parser.add_argument('--fold', type=int, choices=range(5), default=0)
    parser.add_argument('--test_batch_size', type=int, default=1)
    parser.add_argument('--emidec_roi_cache', type=Path,
                        help='Read preprocessed EMIDEC volumes from this directory')
    parser.add_argument('--emidec_roi', action='store_true',
                        help='Use the 112x112 EMIDEC ROI at 1 mm in-plane spacing')
    parser.add_argument('--utah_slice_cache', type=Path,
                        help='Read preprocessed UTAH2018 slices from this directory')
    parser.add_argument('--image_size', type=int, nargs=2, default=(224, 224))
    parser.add_argument('--volume_size', type=int, nargs=3, default=(32,128,128))
    parser.add_argument('--base_channels', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--save_pred', action='store_true')
    parser.add_argument('--output_path', default='./test_predictions')
    parser.add_argument('--csv_output_path', type=Path, default=None,
                        help='Directory for both results CSVs (defaults to --output_path)')
    args = parser.parse_args()
    if args.utah_slice_cache is not None and (args.dataname != 'UTAH2018' or MODEL_REGISTRY[args.modelname] == '3d'):
        parser.error('--utah_slice_cache requires UTAH2018 and a 2D or 2.5D model')
    args.emidec_roi = args.emidec_roi or args.emidec_roi_cache is not None
    if args.emidec_roi:
        if args.dataname != 'EMIDEC' or MODEL_REGISTRY[args.modelname] != '2.5d':
            parser.error('--emidec_roi requires --dataname EMIDEC and a 2.5D model')
        from emidec_data import ROI_SIZE
        args.image_size = ROI_SIZE
    try:
        validate_model_config(args.modelname, args.base_channels, args.image_size, args.volume_size)
    except ValueError as exc:
        parser.error(str(exc))
    if args.test_batch_size < 1 or args.num_workers < 0 or args.base_channels < 8:
        parser.error('Invalid batch size, worker count or base channels')
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available()
                          else f'cuda:{args.gpu_id}')
    config_path = Path(args.pretrained).parent / f'config_fold_{args.fold}.json'
    if config_path.is_file():
        saved = json.loads(config_path.read_text())
        if saved.get('dataname', 'ACDC') != args.dataname:
            parser.error('Checkpoint configuration uses a different dataset')
        if saved.get('emidec_roi', False) != args.emidec_roi:
            parser.error('Checkpoint configuration requires the same --emidec_roi setting as training')
        if saved['modelname'] != args.modelname:
            parser.error('Checkpoint configuration uses a different modelname')
        size_key = 'volume_size' if MODEL_REGISTRY[args.modelname] == '3d' else 'image_size'
        if tuple(saved[size_key]) != tuple(getattr(args, size_key)):
            parser.error(f'Checkpoint configuration requires --{size_key} ' + ' '.join(map(str, saved[size_key])))
        if args.modelname in WAVE_MODELS and saved['base_channels'] != args.base_channels:
            parser.error('Checkpoint configuration uses different base_channels')
    args.csv_path = args.csv_path or str(PROJECT_ROOT / DATASETS[args.dataname])
    num_classes = 2 if args.dataname == 'UTAH2018' else 5 if args.dataname == 'EMIDEC' else 4
    class_names = ('LA',) if num_classes == 2 else ('Cavity', 'MYO', 'Infarction', 'NoReflow') if num_classes == 5 else ('RV', 'MYO', 'LV')
    if args.dataname == 'UTAH2018':
        from utah_data import ensure_folds
        ensure_folds(args.path_image, args.csv_path)
    if args.dataname == 'EMIDEC':
        from emidec_data import ensure_folds
        ensure_folds(args.path_image, args.csv_path)
    frame = pd.read_csv(args.csv_path)
    patients = frame.loc[frame[f'Fold_{args.fold}'] == 0, 'ID'].tolist()
    if not patients:
        raise ValueError('No held-out patients')
    data = build_dataset(args.modelname, args.path_image, patients, mode='val', volume_size=args.volume_size,
                              transforms=transforms.ToTensor(), output_size=args.image_size, dataname=args.dataname, metadata_path=args.metadata_path, emidec_roi=args.emidec_roi,
                              emidec_roi_cache=args.emidec_roi_cache, utah_slice_cache=args.utah_slice_cache)
    loader = DataLoader(data, batch_size=args.test_batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    model = build_model(args.modelname, args.base_channels, args.image_size, args.volume_size, num_classes=num_classes)
    state = torch.load(args.pretrained, map_location='cpu', weights_only=True)
    if 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict({(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}, strict=True)
    model.to(device).eval()
    output_path = Path(args.output_path)
    if args.save_pred:
        output_path.mkdir(parents=True, exist_ok=True)
    scores = metrics.ACDCVolumeDice(num_classes=num_classes)
    rows = []
    current_id, slices, seen = None, None, set()

    def finish(volume_id, prediction, seen_slices):
        record = data.volumes[volume_id]
        if len(seen_slices) != int(record['volume_shape'][0]):
            raise ValueError(f'Incomplete volume: {volume_id}')
        if 'native_image_path' in record:
            record = dict(record, image_path=record['native_image_path'],
                          mask_path=record['native_mask_path'])
        reference = read_phase_image(record)
        if args.emidec_roi:
            from emidec_data import restore_roi_prediction
            prediction = sitk.GetArrayFromImage(restore_roi_prediction(prediction, reference))
        mask = read_phase_image(record, mask=True)
        target = sitk.GetArrayFromImage(mask)
        if args.dataname == 'EMIDEC':
            fields = emidec_metrics(prediction, target, mask.GetSpacing()[::-1])
        else:
            scores.update(prediction[None], target[None], [volume_id])
            dice = scores.compute()[-1]
            # SimpleITK spacing is XYZ; NumPy masks have axes ZYX.
            spacing = tuple(reversed(reference.GetSpacing()))
            distances = np.asarray([
                metrics.surface_distance_metrics(target == c, prediction == c, spacing=spacing)
                for c in range(1, num_classes)
            ])
            distance_fields = {}
            for name, values in zip(('HD', 'HD95', 'ASSD'), distances.T):
                distance_fields[f'{name}_mean_mm'] = float(values.mean())
                distance_fields.update({f'{name}_{c}_mm': float(v) for c, v in zip(class_names, values)})
            fields = dict(Dice_mean=float(dice.mean()), **distance_fields,
                          **{f'Dice_{name}': float(value) for name, value in zip(class_names, dice)})
        rows.append(dict(model=args.modelname, fold=args.fold,
                         checkpoint=str(Path(args.pretrained).resolve()),
                         volume_id=volume_id, patient_id=record['patient_id'],
                         phase=record['phase'], **fields))
        if args.save_pred:
            native = prediction.copy()
            if args.dataname == 'MnM':
                native[prediction == 1] = 3
                native[prediction == 3] = 1
            result = sitk.GetImageFromArray(native)
            result.CopyInformation(reference)
            sitk.WriteImage(result, str(output_path / f'{volume_id}_pred.nii.gz'))

    with torch.no_grad():
        for sample in tqdm(loader, desc=f'{args.dataname} evaluation'):
            logits = model(sample['input'].to(device))
            for i, volume_id in enumerate(sample['volume_id']):
                if MODEL_REGISTRY[args.modelname] == '3d':
                    shape = tuple(int(n) for n in data.volumes[volume_id]['volume_shape'])
                    restored = F.interpolate(logits[i:i+1], size=shape,
                                             mode='trilinear', align_corners=False)
                    prediction = restored.argmax(1)[0].cpu().numpy().astype(np.uint8)
                    finish(volume_id, prediction, set(range(shape[0])))
                    continue
                if volume_id != current_id:
                    if current_id is not None:
                        finish(current_id, slices, seen)
                    current_id = volume_id
                    shape = tuple(data.volumes[volume_id]['volume_shape'])
                    if args.emidec_roi:
                        shape = (shape[0], *args.image_size)
                    slices = np.zeros(shape, dtype=np.uint8)
                    seen = set()
                z = int(sample['slice_index'][i])
                if z in seen:
                    raise ValueError(f'Duplicate slice: {volume_id}/{z}')
                # Restore continuous class scores before argmax, preserving native H/W.
                restored = F.interpolate(logits[i:i+1], size=slices.shape[1:],
                                         mode='bilinear', align_corners=False)
                slices[z] = restored.argmax(1)[0].cpu().numpy().astype(np.uint8)
                seen.add(z)
    if current_id is not None:
        finish(current_id, slices, seen)
    volume_results = pd.DataFrame(rows)
    patient_results = patient_results_table(volume_results)
    if set(patient_results['patient_id']) != set(patients):
        raise ValueError('Patient results do not match the requested held-out patients')
    csv_output_path = args.csv_output_path or output_path
    csv_output_path.mkdir(parents=True, exist_ok=True)
    volume_csv = csv_output_path / f'test_results_fold_{args.fold}.csv'
    patient_csv = csv_output_path / f'patient_results_fold_{args.fold}.csv'
    volume_results.to_csv(volume_csv, index=False, float_format='%.10f')
    patient_results.to_csv(patient_csv, index=False, float_format='%.10f')
    print('Patient-phase results:', volume_csv)
    print('Patient-level results (one row per patient):', patient_csv)
    print('Patients:', len(patient_results))
    if args.dataname == 'EMIDEC':
        print('EMIDEC patient means:')
        for region in ('MYO', 'MI', 'NR'):
            dice = patient_results[f'Dice_{region}'].mean()
            difference = patient_results[f'VolDiff_{region}_mm3'].mean()
            if region == 'MYO':
                distance = patient_results['HD_MYO_mm'].mean()
                extra = f'HD = {distance:.2f} mm'
            else:
                ratio = patient_results[f'VolDiffRatio_{region}_pct'].mean()
                extra = f'VolDiffRatio = {ratio:.2f}%'
            print(f'{region}: Dice = {dice:.2%}, VolDiff = {difference:.2f} mm^3, {extra}')
        return
    mean_dice = scores.compute().mean(axis=0)
    print('Original-grid patient-phase volume Dice:', dict(zip(class_names, mean_dice)))
    print('Mean Dice:', float(mean_dice.mean()))
    for name in ('HD', 'HD95', 'ASSD'):
        columns = [f'{name}_{c}_mm' for c in class_names]
        means = patient_results[columns].to_numpy(dtype=float).mean(axis=0)
        print(f'Original-grid patient-level 3D {name} (mm):', dict(zip(class_names, means)))
        print(f'Mean {name} (mm):', float(means.mean()))
    print('Surface distance empty-mask rule: both empty = 0; one empty = inf (included in means).')



if __name__ == '__main__':
    main()
