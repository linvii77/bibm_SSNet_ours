import random

import numpy as np
import torch
from scipy.ndimage import rotate, zoom
from torch.utils.data import Dataset

from dataloaders.eccv_io import (
    ECCV_ROOT,
    parse_synapse_entry,
    read_amos,
    read_synapse,
    read_synapse_slice,
    read_synapse_volume,
    read_split_lines,
    volume_depth,
)


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = rotate(image, angle, order=0, reshape=False)
    label = rotate(label, angle, order=0, reshape=False)
    return image, label


class SynapseSliceGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))
        return {'image': image, 'label': label}


class SynapseLabeledDataset(Dataset):
    """Slice-level labeled samples from split files such as labeled_20p.txt."""

    def __init__(self, split, transform=None, data_dir=None):
        self.entries = read_split_lines(split, 'synapse')
        self.transform = transform
        self.data_dir = data_dir
        print(f'[synapse/labeled/{split}] {len(self.entries)} slices')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        case_id, slice_idx = parse_synapse_entry(entry)
        image, label = read_synapse_slice(case_id, slice_idx, data_dir=self.data_dir)
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample


class SynapseUnlabeledDataset(Dataset):
    """Volume-level unlabeled samples; random slice per access."""

    def __init__(self, split, transform=None, data_dir=None):
        self.entries = read_split_lines(split, 'synapse')
        self.transform = transform
        self.data_dir = data_dir
        self.depths = {}
        for entry in self.entries:
            case_id, slice_idx = parse_synapse_entry(entry)
            if slice_idx is not None:
                raise ValueError(
                    f'Unlabeled split expects volume ids, got slice entry {entry!r}'
                )
            self.depths[case_id] = volume_depth(case_id, data_dir=self.data_dir)
        print(f'[synapse/unlabeled/{split}] {len(self.entries)} volumes')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        case_id, _ = parse_synapse_entry(entry)
        slice_idx = random.randint(0, self.depths[case_id] - 1)
        image, label = read_synapse_slice(case_id, slice_idx, data_dir=self.data_dir)
        label = np.zeros_like(label)
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample


class SynapseSSLCombinedDataset(Dataset):
    def __init__(self, labeled_split, unlabeled_split, transform=None, data_dir=None):
        self.labeled = SynapseLabeledDataset(labeled_split, transform=transform, data_dir=data_dir)
        self.unlabeled = SynapseUnlabeledDataset(unlabeled_split, transform=transform, data_dir=data_dir)

    def __len__(self):
        return len(self.labeled) + len(self.unlabeled)

    def __getitem__(self, idx):
        if idx < len(self.labeled):
            return self.labeled[idx]
        return self.unlabeled[idx - len(self.labeled)]

    @property
    def labeled_len(self):
        return len(self.labeled)

    @property
    def unlabeled_len(self):
        return len(self.unlabeled)


class SynapseVolumeDataset(Dataset):
    """Volume-level dataset for validation / testing."""

    def __init__(self, split, data_dir=None):
        self.entries = read_split_lines(split, 'synapse')
        self.data_dir = data_dir
        print(f'[synapse/volumes/{split}] {len(self.entries)} volumes')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        case_id, slice_idx = parse_synapse_entry(entry)
        if slice_idx is not None:
            raise ValueError(f'Expected volume id, got {entry!r}')
        image, label = read_synapse_volume(case_id, data_dir=self.data_dir)
        image = np.transpose(image, (2, 0, 1))
        label = np.transpose(label, (2, 0, 1))
        return {
            'image': torch.from_numpy(image.astype(np.float32)).unsqueeze(0),
            'label': torch.from_numpy(label.astype(np.uint8)),
            'case_id': case_id,
        }


class AMOSDataset(Dataset):
    def __init__(self, split, transform=None, unlabeled=False, data_dir=None, repeat=None):
        self.entries = read_split_lines(split, 'amos')
        self.transform = transform
        self.unlabeled = unlabeled
        self.data_dir = data_dir
        self.repeat = repeat if repeat is not None else len(self.entries)
        print(f'[amos/{split}] {len(self.entries)} volumes, repeat={self.repeat} (unlabeled={unlabeled})')

    def __len__(self):
        return self.repeat

    def __getitem__(self, idx):
        data_id = self.entries[idx % len(self.entries)]
        image, label = read_amos(data_id, data_dir=self.data_dir)
        if self.unlabeled:
            label = np.zeros_like(label)
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample


class AMOSSSLCombinedDataset(Dataset):
    def __init__(self, labeled_split, unlabeled_split, transform=None, data_dir=None):
        self.labeled = AMOSDataset(labeled_split, transform=transform, data_dir=data_dir)
        self.unlabeled = AMOSDataset(
            unlabeled_split, transform=transform, unlabeled=True, data_dir=data_dir
        )

    def __len__(self):
        return len(self.labeled) + len(self.unlabeled)

    def __getitem__(self, idx):
        if idx < len(self.labeled):
            return self.labeled[idx]
        return self.unlabeled[idx - len(self.labeled)]

    @property
    def labeled_len(self):
        return len(self.labeled)

    @property
    def unlabeled_len(self):
        return len(self.unlabeled)
