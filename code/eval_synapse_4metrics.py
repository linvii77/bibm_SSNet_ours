"""Evaluate Synapse test set with DSC, HD95, NSD, ASD (ECCV / DHC convention)."""
import argparse
import os
import sys

import numpy as np
import numpy as _np_compat; _np_compat.bool = bool if not hasattr(_np_compat, "bool") else _np_compat.bool
import torch
from medpy import metric
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloaders.eccv_dataset import SynapseVolumeDataset
from dataloaders.eccv_io import ECCV_ROOT
from networks.net_factory import net_factory
from utils import val_eccv

SYNAPSE_CLASS_NAMES = [
    'Aorta', 'Gallbladder', 'Spleen', 'Left Kidney', 'Right Kidney',
    'Liver', 'Stomach', 'Pancreas', 'Duodenum',
    'Portal Vein', 'Vena Cava', 'Left Adrenal', 'Right Adrenal',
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


def predict_volume(image, label, model, num_classes, patch_size):
    image = image.cpu().numpy()
    label = label.cpu().numpy()
    while image.ndim > 3:
        image = image[0]
    while label.ndim > 3:
        label = label[0]
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice_img = image[ind]
        x, y = slice_img.shape
        from scipy.ndimage import zoom
        resized = zoom(slice_img, (patch_size[0] / x, patch_size[1] / y), order=0)
        input_tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().cuda()
        model.eval()
        with torch.no_grad():
            output = model(input_tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().numpy()
            prediction[ind] = zoom(
                out, (x / patch_size[0], y / patch_size[1]), order=0
            )
    return prediction, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eccv_root', type=str, default=ECCV_ROOT)
    parser.add_argument('--exp', type=str, default='SSNet')
    parser.add_argument('--model', type=str, default='unet')
    parser.add_argument('--num_classes', type=int, default=14)
    parser.add_argument('--split_labeled', type=str, default='labeled_20p')
    parser.add_argument('--split_test', type=str, default='test')
    parser.add_argument('--patch_size', type=int, nargs=2, default=[256, 256])
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--nsd_tau', type=float, default=2.0)
    args = parser.parse_args()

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

    test_cls = list(range(1, args.num_classes))
    values = np.zeros((len(db_test), len(test_cls), 4), dtype=np.float64)

    for idx, sampled_batch in enumerate(tqdm(testloader)):
        pred, label = predict_volume(
            sampled_batch['image'],
            sampled_batch['label'],
            net,
            args.num_classes,
            list(args.patch_size),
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

        for ci, cname in enumerate(SYNAPSE_CLASS_NAMES):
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

    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
