import argparse
import logging
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloaders.eccv_dataset import SynapseVolumeDataset
from dataloaders.eccv_io import ECCV_ROOT
from networks.net_factory import net_factory
from utils import val_eccv

parser = argparse.ArgumentParser()
parser.add_argument('--eccv_root', type=str, default=ECCV_ROOT)
parser.add_argument('--exp', type=str, default='SSNet')
parser.add_argument('--model', type=str, default='unet')
parser.add_argument('--num_classes', type=int, default=14)
parser.add_argument('--split_labeled', type=str, default='labeled_20p')
parser.add_argument('--split_test', type=str, default='test')
parser.add_argument('--patch_size', type=int, nargs=2, default=[256, 256])
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    split_tag = args.split_labeled.replace('labeled_', '')
    snapshot_path = './model/Synapse_{}_{}/{}'.format(args.exp, split_tag, args.model)
    data_dir = os.path.join(args.eccv_root, 'Synapse')

    db_test = SynapseVolumeDataset(split=args.split_test, data_dir=data_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)

    net = net_factory(net_type=args.model, in_chns=1, class_num=args.num_classes)
    save_model_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
    net.load_state_dict(torch.load(save_model_path, map_location='cpu'))
    net.cuda()
    net.eval()
    print('loaded weights from', save_model_path)

    metric_list = 0.0
    for sampled_batch in tqdm(testloader):
        metric_i = val_eccv.test_synapse_volume(
            sampled_batch['image'],
            sampled_batch['label'],
            net,
            classes=args.num_classes,
            patch_size=list(args.patch_size),
        )
        metric_list += np.array(metric_i)
    metric_list = metric_list / len(db_test)

    mean_dice = float(np.mean(metric_list[:, 0]))
    mean_hd95 = float(np.mean(metric_list[:, 1]))
    print('per-class dice:', metric_list[:, 0])
    print('mean dice:', mean_dice, 'mean hd95:', mean_hd95)

    out_path = os.path.join(snapshot_path, 'performance_test.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('per-class dice: {}\n'.format(metric_list[:, 0]))
        f.write('per-class hd95: {}\n'.format(metric_list[:, 1]))
        f.write('mean dice: {}\n'.format(mean_dice))
        f.write('mean hd95: {}\n'.format(mean_hd95))
