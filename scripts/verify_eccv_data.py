#!/usr/bin/env python3
"""Smoke-test ECCV data loading without modifying source data."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))

from dataloaders.eccv_dataset import (
    AMOSDataset,
    SynapseLabeledDataset,
    SynapseUnlabeledDataset,
    SynapseVolumeDataset,
)
from dataloaders.eccv_io import ECCV_ROOT, read_amos, read_synapse_slice


def main():
    print('ECCV_ROOT =', ECCV_ROOT)
    data_dir = os.path.join(ECCV_ROOT, 'Synapse')
    case_id = '0007'
    image, label = read_synapse_slice(case_id, 0, data_dir=data_dir)
    print('Synapse slice', case_id, 'image', image.shape, 'label unique', set(label.flatten().tolist()))

    SynapseLabeledDataset('labeled_20p', data_dir=data_dir)
    SynapseUnlabeledDataset('unlabeled_20p', data_dir=data_dir)
    SynapseVolumeDataset('val', data_dir=data_dir)

    amos_dir = os.path.join(ECCV_ROOT, 'AMOS')
    if os.path.isdir(amos_dir):
        image, label = read_amos('amos_0078', data_dir=amos_dir)
        print('AMOS volume amos_0078 image', image.shape, 'label unique count', len(set(label.flatten().tolist())))
        AMOSDataset('labeled_5p', data_dir=amos_dir)
        print('All split files readable. ECCV data was not modified.')
    else:
        print('AMOS dir not found, skipping AMOS checks. Synapse data OK.')


if __name__ == '__main__':
    main()
