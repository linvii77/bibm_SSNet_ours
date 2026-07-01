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
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloaders.dataset import TwoStreamBatchSampler
from dataloaders.eccv_dataset import (
    SynapseSSLCombinedDataset,
    SynapseSliceGenerator,
    SynapseVolumeDataset,
)
from dataloaders.eccv_io import ECCV_ROOT
from networks.net_factory import net_factory
from utils import contrastive_losses, feature_memory, losses, ramps, val_eccv
from utils.fused_proxy import FusedProxyLoss

parser = argparse.ArgumentParser()
parser.add_argument('--eccv_root', type=str, default=ECCV_ROOT, help='ECCV data root (read-only)')
parser.add_argument('--exp', type=str, default='SSNet', help='experiment name')
parser.add_argument('--model', type=str, default='unet', help='model name')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum iterations')
parser.add_argument('--batch_size', type=int, default=24, help='batch size per gpu')
parser.add_argument('--deterministic', type=int, default=1, help='deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--patch_size', type=int, nargs=2, default=[256, 256], help='2D patch size')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=14, help='number of classes')
parser.add_argument('--labeled_bs', type=int, default=12, help='labeled batch size per gpu')
parser.add_argument('--split_labeled', type=str, default='labeled_20p', help='labeled split file')
parser.add_argument('--split_unlabeled', type=str, default='unlabeled_20p', help='unlabeled split file')
parser.add_argument('--split_val', type=str, default='val', help='validation split file')
parser.add_argument('--gpu', type=str, default='0', help='GPU id')
parser.add_argument('--consistency', type=float, default=0.1, help='consistency weight')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency rampup')
parser.add_argument('--magnitude', type=float, default=6.0, help='VAT magnitude')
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


def train(args, snapshot_path):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    patch_size = list(args.patch_size)
    num_classes = args.num_classes
    data_dir = os.path.join(args.eccv_root, 'Synapse')

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    model = net_factory(net_type=args.model, in_chns=1, class_num=num_classes)

    db_train = SynapseSSLCombinedDataset(
        labeled_split=args.split_labeled,
        unlabeled_split=args.split_unlabeled,
        transform=SynapseSliceGenerator(patch_size),
        data_dir=data_dir,
    )
    db_val = SynapseVolumeDataset(split=args.split_val, data_dir=data_dir)

    labeled_idxs = list(range(0, db_train.labeled_len))
    unlabeled_idxs = list(range(db_train.labeled_len, len(db_train)))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs,
        unlabeled_idxs,
        args.batch_size,
        args.batch_size - args.labeled_bs,
    )
    trainloader = DataLoader(
        db_train,
        batch_sampler=batch_sampler,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    prototype_memory = feature_memory.FeatureMemory(elements_per_class=32, n_classes=num_classes)
    optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(n_classes=num_classes)
    adv_loss = losses.VAT2d(epi=args.magnitude, n_classes=num_classes)

    use_fused = args.lambda_cdba > 0 or args.lambda_sac > 0
    if use_fused:
        fused_proxy = FusedProxyLoss(
            in_channels            = 256,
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
    logging.info('%s iterations per epoch', len(trainloader))

    iter_num = 0
    max_iterations = args.max_iterations
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)

    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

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

            labeled_features = labeled_features.permute(0, 2, 3, 1)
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

            unlabeled_features = unlabeled_features.permute(0, 2, 3, 1).reshape(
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

            loss_seg_ce = ce_loss(outputs[:args.labeled_bs], true_labels[:].long())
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
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_seg_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_seg_dice, iter_num)
            writer.add_scalar('info/loss_vat', loss_lds, iter_num)
            writer.add_scalar('info/loss_cl_l', loss_contr_labeled, iter_num)
            writer.add_scalar('info/loss_cl_u', loss_contr_unlabeled, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)
            logging.info(
                'iteration %d : loss : %f, loss_ce: %f, loss_dice: %f, loss_vat: %f, '
                'loss_cl_l: %f, loss_cl_u: %f',
                iter_num,
                loss,
                loss_seg_ce,
                loss_seg_dice,
                loss_lds,
                loss_contr_labeled,
                loss_contr_unlabeled,
            )

            if iter_num > 0 and iter_num % 200 == 0:
                performance, mean_hd95 = val_eccv.validate_synapse_volumes(
                    valloader, model, num_classes, patch_size
                )
                writer.add_scalar('info/val_mean_dice', performance, iter_num)
                writer.add_scalar('info/val_mean_hd95', mean_hd95, iter_num)
                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(
                        snapshot_path,
                        'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)),
                    )
                    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best_path)
                logging.info(
                    'iteration %d : mean_dice : %f mean_hd95 : %f',
                    iter_num,
                    performance,
                    mean_hd95,
                )

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break

    writer.close()
    return 'Training Finished!'


if __name__ == '__main__':
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    split_tag = args.split_labeled.replace('labeled_', '')
    snapshot_path = './model/Synapse_{}_{}/{}'.format(args.exp, split_tag, args.model)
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
    train(args, snapshot_path)
