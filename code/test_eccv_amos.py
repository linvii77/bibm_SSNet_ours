import argparse
import os

import numpy as np
import numpy as _np_compat; _np_compat.bool = bool if not hasattr(_np_compat, "bool") else _np_compat.bool
import torch
from medpy import metric
from tqdm import tqdm

from dataloaders.eccv_io import ECCV_ROOT, read_amos, read_split_lines
from networks.net_factory import net_factory
from utils import test_3d_patch

parser = argparse.ArgumentParser()
parser.add_argument('--eccv_root', type=str, default=ECCV_ROOT)
parser.add_argument('--exp', type=str, default='SSNet')
parser.add_argument('--model', type=str, default='VNet')
parser.add_argument('--num_classes', type=int, default=16)
parser.add_argument('--split_labeled', type=str, default='labeled_20p')
parser.add_argument('--split_test', type=str, default='test')
parser.add_argument('--patch_size', type=int, nargs=3, default=[64, 128, 128])
parser.add_argument('--n_filters', type=int, default=32, help='VNet base filters')
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()


def evaluate_case(model, image, label, patch_size, num_classes):
    stride_xy = max(patch_size[1] // 4, 16)
    stride_z = max(patch_size[0] // 4, 4)
    prediction, _ = test_3d_patch.test_single_case(
        model,
        image,
        stride_xy=stride_xy,
        stride_z=stride_z,
        patch_size=tuple(patch_size),
        num_classes=num_classes,
    )
    dice_per_class = {}
    hd95_per_class = {}
    for cls in range(1, num_classes):
        pred_mask = prediction == cls
        gt_mask = label == cls
        if gt_mask.sum() == 0:
            continue
        if pred_mask.sum() == 0:
            dice_per_class[cls] = 0.0
            hd95_per_class[cls] = 0.0
        else:
            dice_per_class[cls] = float(metric.binary.dc(pred_mask, gt_mask))
            hd95_per_class[cls] = float(metric.binary.hd95(pred_mask, gt_mask))
    return dice_per_class, hd95_per_class


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    split_tag = args.split_labeled.replace('labeled_', '')
    snapshot_path = './model/AMOS_{}_{}/{}'.format(args.exp, split_tag, args.model)
    data_dir = os.path.join(args.eccv_root, 'AMOS')
    test_ids = read_split_lines(args.split_test, 'amos')

    model = net_factory(
        net_type=args.model, in_chns=1, class_num=args.num_classes, mode='test', n_filters=args.n_filters
    )
    save_model_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
    if not os.path.isfile(save_model_path):
        save_model_path = os.path.join(snapshot_path, '{}_final_model.pth'.format(args.model))
    if not os.path.isfile(save_model_path):
        raise FileNotFoundError('No checkpoint found in {}'.format(snapshot_path))
    model.load_state_dict(torch.load(save_model_path, map_location='cpu'))
    model.cuda()
    model.eval()
    print('loaded weights from', save_model_path)

    case_results = []
    all_dice = []
    all_hd95 = []
    class_dice_sum = {cls: [] for cls in range(1, args.num_classes)}
    class_hd95_sum = {cls: [] for cls in range(1, args.num_classes)}

    for data_id in tqdm(test_ids):
        image, label = read_amos(data_id, data_dir=data_dir)
        dice_per_class, hd95_per_class = evaluate_case(
            model, image, label, args.patch_size, args.num_classes
        )
        if dice_per_class:
            case_mean_dice = float(np.mean(list(dice_per_class.values())))
            case_mean_hd95 = float(np.mean(list(hd95_per_class.values())))
            all_dice.append(case_mean_dice)
            all_hd95.append(case_mean_hd95)
            case_results.append({
                'id': data_id,
                'mean_dice': case_mean_dice,
                'mean_hd95': case_mean_hd95,
                'dice_per_class': dice_per_class,
                'hd95_per_class': hd95_per_class,
            })
            for cls, val in dice_per_class.items():
                class_dice_sum[cls].append(val)
            for cls, val in hd95_per_class.items():
                class_hd95_sum[cls].append(val)

    mean_dice = float(np.mean(all_dice)) if all_dice else 0.0
    mean_hd95 = float(np.mean(all_hd95)) if all_hd95 else 0.0
    class_mean_dice = {
        cls: float(np.mean(vals)) for cls, vals in class_dice_sum.items() if vals
    }
    class_mean_hd95 = {
        cls: float(np.mean(vals)) for cls, vals in class_hd95_sum.items() if vals
    }

    print('checkpoint:', save_model_path)
    print('test cases:', len(test_ids))
    print('overall mean dice:', mean_dice, 'mean hd95:', mean_hd95)
    print('per-class mean dice:', class_mean_dice)

    out_path = os.path.join(snapshot_path, 'performance_test.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('checkpoint: {}\n'.format(save_model_path))
        f.write('split_test: {}\n'.format(args.split_test))
        f.write('num_test_cases: {}\n'.format(len(test_ids)))
        f.write('overall mean dice: {:.4f}\n'.format(mean_dice))
        f.write('overall mean hd95: {:.4f}\n'.format(mean_hd95))
        f.write('\n=== per-class mean dice / hd95 ===\n')
        for cls in sorted(class_mean_dice.keys()):
            f.write(
                'class {:2d}: dice={:.4f}  hd95={:.4f}  (n={})\n'.format(
                    cls,
                    class_mean_dice[cls],
                    class_mean_hd95.get(cls, 0.0),
                    len(class_dice_sum[cls]),
                )
            )
        f.write('\n=== per-case results ===\n')
        for row in sorted(case_results, key=lambda x: x['id']):
            f.write(
                '{}  mean_dice={:.4f}  mean_hd95={:.4f}  dice={}  hd95={}\n'.format(
                    row['id'],
                    row['mean_dice'],
                    row['mean_hd95'],
                    row['dice_per_class'],
                    row['hd95_per_class'],
                )
            )
