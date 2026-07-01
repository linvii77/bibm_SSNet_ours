import argparse
import logging
import os
import random
import shutil
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataloaders.dataset import RandomCrop, ToTensor
from dataloaders.eccv_dataset import AMOSDataset


class AMOSSafeAugment:
    """Safe 3D augmentation for AMOS: flip only on AP (axis 0) and SI (axis 2).
    Skips axis-1 (L/R) flips and in-plane rotations that swap Left/Right Kidney."""
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        if np.random.random() > 0.5:
            image = np.flip(image, axis=0).copy()
            label = np.flip(label, axis=0).copy()
        if np.random.random() > 0.5:
            image = np.flip(image, axis=2).copy()
            label = np.flip(label, axis=2).copy()
        return {'image': image, 'label': label}
from dataloaders.eccv_io import ECCV_ROOT, read_amos, read_split_lines
from networks.net_factory import net_factory
from utils import contrastive_losses, feature_memory, losses, ramps, test_3d_patch
from utils.fused_proxy import FusedProxyLoss

parser = argparse.ArgumentParser()
parser.add_argument('--eccv_root', type=str, default=ECCV_ROOT, help='ECCV data root (read-only)')
parser.add_argument('--exp', type=str, default='SSNet', help='experiment name')
parser.add_argument('--model', type=str, default='VNet', help='model name')
parser.add_argument('--max_iteration', type=int, default=30000, help='maximum iterations (~291 epochs)')
parser.add_argument('--batch_size', type=int, default=4, help='batch size per gpu')
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled batch size per gpu')
parser.add_argument('--base_lr', type=float, default=0.01, help='learning rate (match Synapse SS-Net; was 0.001)')
parser.add_argument('--n_filters', type=int, default=32, help='VNet base filters (DHC uses 32)')
parser.add_argument('--deterministic', type=int, default=1, help='deterministic training')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=16, help='number of classes')
parser.add_argument('--split_labeled', type=str, default='labeled_20p', help='labeled split file')
parser.add_argument('--split_unlabeled', type=str, default='unlabeled_20p', help='unlabeled split file')
parser.add_argument('--split_eval', type=str, default='eval', help='evaluation split during training')
parser.add_argument('--gpu', type=str, default='0', help='GPU id')
parser.add_argument('--consistency', type=float, default=1.0, help='consistency weight')
parser.add_argument('--consistency_rampup', type=float, default=40.0, help='consistency rampup')
parser.add_argument('--magnitude', type=float, default=10.0, help='VAT magnitude')
parser.add_argument('--patch_size', type=int, nargs=3, default=[64, 128, 128], help='3D patch size')
parser.add_argument('--lambda_cdba',           type=float, default=0.0)
parser.add_argument('--lambda_sac',            type=float, default=0.0)
parser.add_argument('--lambda_var',            type=float, default=0.2)
parser.add_argument('--vapl_warmup',           type=int,   default=3000)
parser.add_argument('--variation_warmup',      type=int,   default=3000)
parser.add_argument('--embedding_dim',         type=int,   default=256)
parser.add_argument('--max_samples_per_class', type=int,   default=200)
args = parser.parse_args()


def get_current_consistency_weight(epoch):
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def validate_amos(model, num_classes, patch_size, data_dir, split_eval):
    eval_ids = read_split_lines(split_eval, 'amos')
    dice_scores = []
    stride_xy = max(patch_size[1] // 4, 16)
    stride_z = max(patch_size[0] // 4, 4)
    for data_id in eval_ids:
        image, label = read_amos(data_id, data_dir=data_dir)
        prediction, _ = test_3d_patch.test_single_case(
            model,
            image,
            stride_xy=stride_xy,
            stride_z=stride_z,
            patch_size=tuple(patch_size),
            num_classes=num_classes,
        )
        dice_per_class = []
        for cls in range(1, num_classes):
            pred_mask = prediction == cls
            gt_mask = label == cls
            if pred_mask.sum() == 0 and gt_mask.sum() == 0:
                continue
            if pred_mask.sum() == 0 or gt_mask.sum() == 0:
                dice_per_class.append(0.0)
            else:
                from medpy import metric

                dice_per_class.append(metric.binary.dc(pred_mask, gt_mask))
        if dice_per_class:
            dice_scores.append(float(np.mean(dice_per_class)))
    if not dice_scores:
        return 0.0
    return float(np.mean(dice_scores))


if __name__ == '__main__':
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)

    split_tag = args.split_labeled.replace('labeled_', '')
    snapshot_path = './model/AMOS_{}_{}/{}'.format(args.exp, split_tag, args.model)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('./code/', snapshot_path + '/code', shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(
        filename=snapshot_path + '/log.txt',
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    patch_size = tuple(args.patch_size)
    num_classes = args.num_classes
    data_dir = os.path.join(args.eccv_root, 'AMOS')

    model = net_factory(
        net_type=args.model, in_chns=1, class_num=num_classes, mode='train', n_filters=args.n_filters
    )
    prototype_memory = feature_memory.FeatureMemory(elements_per_class=32, n_classes=num_classes)

    train_transform = transforms.Compose([
        AMOSSafeAugment(),
        RandomCrop(patch_size),
        ToTensor(),
    ])
    db_unlabeled = AMOSDataset(
        args.split_unlabeled, transform=train_transform, unlabeled=True, data_dir=data_dir
    )
    db_labeled = AMOSDataset(
        args.split_labeled,
        transform=train_transform,
        data_dir=data_dir,
        repeat=len(db_unlabeled),
    )

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    unlabeled_bs = args.batch_size - args.labeled_bs
    labeled_loader = DataLoader(
        db_labeled,
        batch_size=args.labeled_bs,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
    )
    unlabeled_loader = DataLoader(
        db_unlabeled,
        batch_size=unlabeled_bs,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
    )

    dice_loss = losses.DiceLoss(n_classes=num_classes)
    adv_loss = losses.VAT3d(epi=args.magnitude, n_classes=num_classes)
    optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)

    use_fused = args.lambda_cdba > 0 or args.lambda_sac > 0
    if use_fused:
        fused_proxy = FusedProxyLoss(
            in_channels            = args.n_filters * 16,
            num_classes            = num_classes,
            embedding_dim          = args.embedding_dim,
            lambda_var             = args.lambda_var,
            ignore_index           = 255,
            tau_var                = 5.0,
            max_samples_per_class  = args.max_samples_per_class,
            variation_warmup_iters = args.variation_warmup,
        ).cuda()
        optimizer.add_param_group({'params': fused_proxy.parameters()})

    writer = SummaryWriter(snapshot_path + '/log')
    iters_per_epoch = min(len(labeled_loader), len(unlabeled_loader))
    logging.info('%s iterations per epoch (labeled=%s, unlabeled=%s)',
                 iters_per_epoch, len(labeled_loader), len(unlabeled_loader))

    iter_num = 0
    best_dice = 0.0
    max_iterations = args.max_iteration
    max_epoch = max_iterations // iters_per_epoch + 1
    iterator = tqdm(range(max_epoch), ncols=70)

    for _ in iterator:
        for batch_l, batch_u in zip(labeled_loader, unlabeled_loader):
            image_l, label_l = batch_l['image'], batch_l['label']
            image_u, label_u = batch_u['image'], batch_u['label']
            volume_batch = torch.cat([image_l, image_u], dim=0).cuda()
            label_batch = torch.cat([label_l, label_u], dim=0).cuda()

            model.train()
            if use_fused:
                outputs, embedding, feat = model(volume_batch, return_features=True)
            else:
                outputs, embedding = model(volume_batch)
            outputs_soft = F.softmax(outputs, dim=1)
            labeled_features = embedding[:args.labeled_bs, ...]
            unlabeled_features = embedding[args.labeled_bs:, ...]
            y = outputs_soft[:args.labeled_bs]
            true_labels = label_batch[:args.labeled_bs]

            _, prediction_label = torch.max(y, dim=1)
            _, pseudo_label = torch.max(outputs_soft[args.labeled_bs:], dim=1)

            mask_prediction_correctly = (
                (prediction_label == true_labels).float() * (prediction_label > 0).float()
            ).bool()

            labeled_features = labeled_features.permute(0, 2, 3, 4, 1)
            labels_correct = true_labels[mask_prediction_correctly]
            labeled_features_correct = labeled_features[mask_prediction_correctly, ...]

            with torch.no_grad():
                model.eval()
                proj_labeled_features_correct = model.projection_head(labeled_features_correct)
                model.train()

            prototype_memory.add_features_from_sample_learned(
                model, proj_labeled_features_correct, labels_correct
            )

            labeled_features_all = labeled_features.reshape(-1, labeled_features.size()[-1])
            labeled_labels = true_labels.reshape(-1)
            proj_labeled_features_all = model.projection_head(labeled_features_all)
            pred_labeled_features_all = model.prediction_head(proj_labeled_features_all)
            loss_contr_labeled = contrastive_losses.contrastive_class_to_class_learned_memory(
                model,
                pred_labeled_features_all,
                labeled_labels,
                num_classes,
                prototype_memory.memory,
            )

            unlabeled_features = unlabeled_features.permute(0, 2, 3, 4, 1).reshape(
                -1, labeled_features.size()[-1]
            )
            pseudo_label = pseudo_label.reshape(-1)
            proj_feat_unlabeled = model.projection_head(unlabeled_features)
            pred_feat_unlabeled = model.prediction_head(proj_feat_unlabeled)
            loss_contr_unlabeled = contrastive_losses.contrastive_class_to_class_learned_memory(
                model,
                pred_feat_unlabeled,
                pseudo_label,
                num_classes,
                prototype_memory.memory,
            )

            loss_seg = F.cross_entropy(outputs[:args.labeled_bs], true_labels)
            loss_seg_dice = dice_loss(y, true_labels.unsqueeze(1))
            loss_lds = adv_loss(model, volume_batch)

            consistency_weight = get_current_consistency_weight(iter_num // 150)
            loss = loss_seg_dice + consistency_weight * (
                loss_lds + 0.1 * (loss_contr_labeled + loss_contr_unlabeled)
            )

            sac_active  = use_fused and args.lambda_sac > 0
            cdba_active = use_fused and args.lambda_cdba > 0 and iter_num >= args.vapl_warmup
            if sac_active or cdba_active:
                loss_cdba, loss_sac, fp_stats = fused_proxy(
                    feat, true_labels, args.labeled_bs, iter_num=iter_num)
                loss_fp = torch.zeros(1).cuda()
                if sac_active:
                    loss_fp = loss_fp + args.lambda_sac * loss_sac
                if cdba_active:
                    loss_fp = loss_fp + args.lambda_cdba * loss_cdba
                loss = loss + loss_fp
                writer.add_scalar('fp/loss_sac',  fp_stats.loss_sac,  iter_num)
                writer.add_scalar('fp/loss_cdba', fp_stats.loss_cdba, iter_num)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            iter_num += 1

            writer.add_scalar('1_Loss/loss_dice', loss_seg_dice, iter_num)
            writer.add_scalar('1_Loss/loss_ce', loss_seg, iter_num)
            writer.add_scalar('1_Loss/loss_lds', loss_lds, iter_num)
            writer.add_scalar('1_Loss/loss_cl_l', loss_contr_labeled, iter_num)
            writer.add_scalar('1_Loss/loss_cl_u', loss_contr_unlabeled, iter_num)
            writer.add_scalar('3_consist_weight', consistency_weight, iter_num)
            logging.info(
                'iteration %d : loss : %03f, loss_dice: %03f, loss_lds: %03f, '
                'loss_cl_l: %03f, loss_cl_u: %03f',
                iter_num,
                loss,
                loss_seg_dice,
                loss_lds,
                loss_contr_labeled,
                loss_contr_unlabeled,
            )

            if iter_num >= 2000 and iter_num % 200 == 0:
                model.eval()
                dice_sample = validate_amos(
                    model, num_classes, patch_size, data_dir, args.split_eval
                )
                logging.info('iteration %d : eval_mean_dice : %f', iter_num, dice_sample)
                if dice_sample >= best_dice:
                    best_dice = round(dice_sample, 4)
                    save_mode_path = os.path.join(
                        snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, best_dice)
                    )
                    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best_path)
                    logging.info('save best model to %s', save_mode_path)
                writer.add_scalar('4_Var_dice/Dice', dice_sample, iter_num)
                writer.add_scalar('4_Var_dice/Best_dice', best_dice, iter_num)
                model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break

    final_path = os.path.join(snapshot_path, '{}_final_model.pth'.format(args.model))
    torch.save(model.state_dict(), final_path)
    logging.info('saved final model to %s (best_dice=%f)', final_path, best_dice)
    writer.close()
