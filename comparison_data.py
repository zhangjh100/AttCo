"""ACDC native 2D slices and true 3D phase-volume inputs."""
import numpy as np
import torch
from scipy.ndimage import zoom, rotate
from dataset import ACDCDataset
from models.baselines import MODEL_REGISTRY
from mnm_data import MnMDataset
from emidec_data import EMIDECAugmentation, EMIDECDataset

class ACDCSliceDataset(ACDCDataset):
    def __getitem__(self,index):
        sample=super().__getitem__(index)
        # The same center slice, never neighboring slices disguised as RGB.
        sample['input']=sample['input'][1:2].contiguous()
        return sample

class ACDCVolumeDataset(ACDCDataset):
    def __init__(self,*args,volume_size=(32,128,128),augment=False,volume_transform=None,**kwargs):
        super().__init__(*args,transforms=None,output_size=None,**kwargs)
        self.volume_ids=list(self.volumes)
        self.volume_size=tuple(volume_size); self.augment=augment
        self.volume_transform = volume_transform
    def __len__(self): return len(self.volume_ids)
    def __getitem__(self,index):
        key=self.volume_ids[index]; record=self.volumes[key]
        x,y=self._load_volume(key)
        factors=tuple(n/o for n,o in zip(self.volume_size,x.shape))
        x=zoom(x,factors,order=1,prefilter=False)
        if y is not None: y=zoom(y,factors,order=0,prefilter=False)
        if self.volume_transform is not None:
            augmented = self.volume_transform({'input': x, 'target': y})
            x, y = augmented['input'], augmented['target']
        elif self.augment:
            for axis in (1,2):
                if np.random.random()<0.5:
                    x=np.flip(x,axis).copy()
                    if y is not None: y=np.flip(y,axis).copy()
            if np.random.random()<0.5:
                angle=np.random.uniform(-15,15)
                x=rotate(x,angle,axes=(1,2),reshape=False,order=1,prefilter=False)
                if y is not None: y=rotate(y,angle,axes=(1,2),reshape=False,order=0,prefilter=False)
        sample={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in record.items()}
        sample.update(input=torch.from_numpy(np.ascontiguousarray(x[None])).float(),volume_id=key,id=key)
        if y is not None: sample['target']=torch.from_numpy(np.ascontiguousarray(y)).long()
        return sample

class MnMSliceDataset(ACDCSliceDataset, MnMDataset):
    pass


class MnMVolumeDataset(ACDCVolumeDataset, MnMDataset):
    pass


class EMIDECSliceDataset(ACDCSliceDataset, EMIDECDataset):
    pass

class EMIDECVolumeDataset(ACDCVolumeDataset, EMIDECDataset):
    pass

from utah_data import UTAH2018Dataset

class UTAH2018SliceDataset(ACDCSliceDataset, UTAH2018Dataset):
    pass

class UTAH2018VolumeDataset(ACDCVolumeDataset, UTAH2018Dataset):
    pass

def build_dataset(name,path,patients,mode='train',output_size=(224,224),volume_size=(32,128,128),transforms=None,
                  dataname='ACDC', metadata_path=None, emidec_roi=False, emidec_roi_cache=None, utah_slice_cache=None):
    if (emidec_roi or emidec_roi_cache is not None) and (dataname != 'EMIDEC' or MODEL_REGISTRY[name] != '2.5d'):
        raise ValueError('EMIDEC physical ROI requires EMIDEC and a 2.5D model')
    if utah_slice_cache is not None and (dataname != 'UTAH2018' or MODEL_REGISTRY[name] == '3d'):
        raise ValueError('UTAH2018 slice cache requires a UTAH2018 2D or 2.5D model')
    if dataname == 'UTAH2018':
        dim = MODEL_REGISTRY[name]
        if dim == '3d':
            return UTAH2018VolumeDataset(path, patients, mode=mode, volume_size=volume_size, augment=mode=='train')
        cls = UTAH2018SliceDataset if dim == '2d' else UTAH2018Dataset
        return cls(path, patients, mode=mode, output_size=output_size, transforms=transforms, slice_cache=utah_slice_cache)
    if dataname == 'EMIDEC':
        dim = MODEL_REGISTRY[name]
        if dim == '3d':
            volume_transform = EMIDECAugmentation() if mode == 'train' else None
            return EMIDECVolumeDataset(path, patients, mode=mode, volume_size=volume_size,
                                       volume_transform=volume_transform)
        cls = EMIDECSliceDataset if dim == '2d' else EMIDECDataset
        return cls(path, patients, mode=mode, output_size=output_size, transforms=transforms,
                   physical_roi=emidec_roi, roi_cache=emidec_roi_cache)
    if dataname not in ('ACDC','MnM'):
        raise ValueError(f'Unknown dataset: {dataname}')
    extra = dict(metadata_path=metadata_path) if dataname == 'MnM' else {}
    dim=MODEL_REGISTRY[name]
    if dim=='3d':
        cls = MnMVolumeDataset if dataname == 'MnM' else ACDCVolumeDataset
        return cls(path,patients,mode=mode,volume_size=volume_size,augment=mode=='train',**extra)
    cls = (MnMSliceDataset if dim=='2d' else MnMDataset) if dataname == 'MnM' else (ACDCSliceDataset if dim=='2d' else ACDCDataset)
    return cls(path,patients,mode=mode,output_size=output_size,transforms=transforms,**extra)
