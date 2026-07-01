"""Evaluate AMOS test set with DSC, HD95, NSD, ASD (ECCV / DHC convention)."""
import argparse
import os

import numpy as np
import numpy as _np_compat; _np_compat.bool = bool if not hasattr(_np_compat, "bool") else _np_compat.bool
import torch
from medpy import metric
from scipy.ndimage import binary_erosion, distance_transform_edt
from tqdm import tqdm

from dataloaders.eccv_io import ECCV_ROOT, read_amos, read_split_lines
from networks.net_factory import net_factory
from utils import test_3d_patch

AMOS_CLASS_NAMES = [
    'Spleen', 'Right Kidney', 'Left Kidney', 'Gallbladder', 'Esophagus',
    'Liver', 'Stomach', 'Aorta', 'IVC', 'Pancreas',
    'Right Adrenal', 'Left Adrenal', 'Duodenum', 'Bladder', 'Prostate/Uterus',
]


def surface_distances(pred, label):
    pred = pred.astype(bool)
    label = label.astype(bool)
    pred_surf = pred ^ binary_erosion(pred, iterations=1)
    label_surf = label ^ binary_erosion(label, iterations=1)
    dt_label = distance_transform_edt(~label)
    dt_pred = distance_transform_edt(~pred)
    d_p2l = dt_label[pred_surf].astype(np.float32)
    d_l2p = dt_pred[label_surf].astype(np.float32)
    return d_p2l, d_l2p


def nsd(pred, label, tau):
    if pred.sum() == 0 and label.sum() == 0:
        return 100.0
    if pred.sum() == 0 or label.sum() == 0:
        return 0.0
    d_p2l, d_l2p = surface_distances(pred, label)
    if len(d_p2l) == 0 and len(d_l2p) == 0:
        return 100.0
    n = np.sum(d_p2l <= tau) + np.sum(d_l2p <= tau)
    d = len(d_p2l) + len(d_l2p)
    return float(n) / float(d) * 100.0


def metrics_one_class(pred_i, label_i, tau):
    p = pred_i.astype(bool)
    l = label_i.astype(bool)
    if not p.any() and not l.any():
        return 100.0, 0.0, 100.0, 0.0
    if not p.any() or not l.any():
        return 0.0, 128.0, 0.0, 128.0
    dc = metric.binary.dc(p, l) * 100.0
    hd = metric.binary.hd95(p, l)
    asd_ = metric.binary.asd(p, l)
    nsd_ = nsd(p, l, tau)
    return float(dc), float(hd), float(nsd_), float(asd_)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eccv_root', type=str, default=ECCV_ROOT)
    parser.add_argument('--exp', type=str, default='SSNet')
    parser.add_argument('--model', type=str, default='VNet')
    parser.add_argument('--num_classes', type=int, default=16)
    parser.add_argument('--split_labeled', type=str, default='labeled_5p')
    parser.add_argument('--split_test', type=str, default='test')
    parser.add_argument('--patch_size', type=int, nargs=3, default=[64, 128, 128])
    parser.add_argument('--n_filters', type=int, default=32)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--nsd_tau', type=float, default=2.0)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    split_tag = args.split_labeled.replace('labeled_', '')
    snapshot_path = './model/AMOS_{}_{}/{}'.format(args.exp, split_tag, args.model)
    data_dir = os.path.join(args.eccv_root, 'AMOS')
    test_ids = read_split_lines(args.split_test, 'amos')
    test_cls = list(range(1, args.num_classes))

    net = net_factory(
        net_type=args.model, in_chns=1, class_num=args.num_classes,
        mode='test', n_filters=args.n_filters,
    )
    ckpt = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
    net.load_state_dict(torch.load(ckpt, map_location='cpu'))
    net.cuda().eval()
    print('loaded', ckpt)

    stride_xy = max(args.patch_size[1] // 4, 16)
    stride_z = max(args.patch_size[0] // 4, 4)
    values = np.zeros((len(test_ids), len(test_cls), 4), dtype=np.float64)

    for idx, data_id in enumerate(tqdm(test_ids)):
        image, label = read_amos(data_id, data_dir=data_dir)
        pred, _ = test_3d_patch.test_single_case(
            net, image, stride_xy=stride_xy, stride_z=stride_z,
            patch_size=tuple(args.patch_size), num_classes=args.num_classes,
        )
        for ci, cls in enumerate(test_cls):
            values[idx, ci] = metrics_one_class(
                pred == cls, label == cls, args.nsd_tau
            )

    cls_mean = values.mean(axis=0)
    out_path = os.path.join(snapshot_path, 'evaluation_4metrics.txt')

    with open(out_path, 'w', encoding='utf-8') as fw:
        header = f"{'Class':<20} {'DSC':>7} {'HD95':>7} {'NSD':>7} {'ASD':>7}"
        fw.write(header + '\n')
        fw.write('-' * 50 + '\n')
        print(header)
        print('-' * 50)
        for ci, cname in enumerate(AMOS_CLASS_NAMES):
            row = (
                f'{cname:<20} {cls_mean[ci, 0]:>7.1f} {cls_mean[ci, 1]:>7.1f}'
                f' {cls_mean[ci, 2]:>7.1f} {cls_mean[ci, 3]:>7.1f}'
            )
            print(row)
            fw.write(row + '\n')
        fw.write('-' * 50 + '\n')
        summary = (
            f'Mean  DSC={cls_mean[:, 0].mean():.2f}  HD95={cls_mean[:, 1].mean():.2f}'
            f'  NSD={cls_mean[:, 2].mean():.2f}  ASD={cls_mean[:, 3].mean():.2f}'
        )
        print(summary)
        fw.write(summary + '\n')
    print(f'Saved -> {out_path}')


if __name__ == '__main__':
    main()
