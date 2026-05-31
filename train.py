import os
import time
import copy
import argparse
from pathlib import Path
import re
import torch
import torch.nn as nn
from skimage import io
from torch import optim
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

working_path = os.path.dirname(os.path.abspath(__file__))


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "1", "y"):
        return True
    if value in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


from utils.loss import (CrossEntropyLoss2d, weighted_BCE_logits, ChangeSimilarity,
                         StructureRefineLoss, SBTILoss)
from utils.utils import accuracy, SCDD_eval_all, AverageMeter
from utils.common import ScaleInOutput, CosOneCycle


from datasets import RS_ST as RS
from main_model import ChangeDetection

NET_NAME = 'PB_SAM'
DATA_NAME = 'SECOND'
args = {
    'train_batch_size': 2,
    'val_batch_size': 2,
    'lr': 0.1,
    'epochs': 100,
    'gpu': True,
    'psd_TTA': True,
    'lr_decay_power': 1.5,
    'train_crop_size': False,
    'weight_decay': 5e-4,
    'momentum': 0.9,
    'print_freq': 50,
    'predict_step': 5,
    'pseudo_thred': 0.8,
    'pred_dir': os.path.join(working_path, 'results', DATA_NAME),
    'chkpt_dir': os.path.join(working_path, 'checkpoints', DATA_NAME),
    'log_dir': os.path.join(working_path, 'logs', DATA_NAME, NET_NAME),
    'load_path': os.path.join(working_path, 'checkpoints', DATA_NAME, '')
}

if not os.path.exists(args['log_dir']): os.makedirs(args['log_dir'])
if not os.path.exists(args['pred_dir']): os.makedirs(args['pred_dir'])
if not os.path.exists(args['chkpt_dir']): os.makedirs(args['chkpt_dir'])
writer = SummaryWriter(args['log_dir'])
scale = ScaleInOutput(512)

def resolve_resume_path(resume_arg, ckpt_dir):
    if not resume_arg:
        return None
    if resume_arg.lower() == "latest":
        candidates = sorted(
            Path(ckpt_dir).glob("*.pth"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        return str(candidates[0]) if candidates else None
    return resume_arg


def infer_start_epoch_from_ckpt(ckpt_path: str):
    # Example: PB_SAM_40e_mIoUxx_xx.pth -> start from epoch 41
    match = re.search(r'_(\d+)e_', os.path.basename(ckpt_path))
    if match:
        return int(match.group(1)) + 1
    return 0

def main(opt):
    net = ChangeDetection(opt).cuda()
    teacher_model = None
    if getattr(opt, 'teacher_ckpt', ''):
        teacher_opt = copy.deepcopy(opt)
        teacher_opt.model_variant = 'v0'
        teacher_opt.use_moat = True
        teacher_opt.light_prior = None
        teacher_opt.share_prompt_projection = None
        teacher_opt.prompt_dim = None
        teacher_opt.refiner_dim = None
        teacher_opt.refiner_lightweight = None
        teacher_opt.interaction_stride = None
        teacher_opt.depthwise_interaction = None
        teacher_opt.semantic_decoder = 'afpn'
        teacher_opt.light_head = None
        teacher_opt.light_change_neck = False
        teacher_opt.pretrain = ''
        teacher_model = ChangeDetection(teacher_opt).cuda()
        teacher_state = torch.load(opt.teacher_ckpt, map_location='cpu')
        teacher_model.load_state_dict(teacher_state, strict=False)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False
        print(f"Loaded distillation teacher from: {opt.teacher_ckpt}")

    start_epoch = 0
    resume_path = resolve_resume_path(opt.resume, args['chkpt_dir'])
    if resume_path:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        state_dict = torch.load(resume_path, map_location="cpu")
        net.load_state_dict(state_dict, strict=False)
        print(f"Resumed from checkpoint: {resume_path}")
        start_epoch = infer_start_epoch_from_ckpt(resume_path)
        print(f"Start epoch set to: {start_epoch}")

    train_set = RS.Data('train', random_flip=True)
    train_loader = DataLoader(train_set, batch_size=args['train_batch_size'], shuffle=True)
    val_set = RS.Data('val')
    val_loader = DataLoader(val_set, batch_size=args['val_batch_size'], shuffle=False)

    criterion = CrossEntropyLoss2d(ignore_index=0).cuda()
    optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()), lr=args['lr'],
                          weight_decay=args['weight_decay'], momentum=args['momentum'], nesterov=True)

    train(train_loader, net, criterion, optimizer, val_loader, opt, start_epoch, teacher_model)
    writer.close()
    print('Training finished.')

def train(train_loader, net, criterion, optimizer, val_loader, opt, start_epoch=0, teacher_model=None):
    bestaccT = 0
    bestFscdV = 0.0
    bestloss = 1.0
    begin_time = time.time()
    all_iters = float(len(train_loader) * args['epochs'])
    criterion_sc = ChangeSimilarity().cuda()

    # PB-SAM losses
    use_pb = getattr(opt, 'use_pb', True)
    criterion_struct = StructureRefineLoss().cuda() if use_pb else None
    criterion_sbti = SBTILoss(alpha=10.0).cuda() if use_pb else None

    lambda_chg = getattr(opt, 'lambda_chg', 1.0)
    lambda_bd  = getattr(opt, 'lambda_bd', 1.0)
    lambda_sbti = getattr(opt, 'lambda_sbti', 0.5)
    lambda_kd = getattr(opt, 'distill_weight', 0.0)
    distill_temperature = getattr(opt, 'distill_temperature', 4.0)

    curr_epoch = start_epoch
    while True:
        torch.cuda.empty_cache()
        net.train()

        start = time.time()
        acc_meter = AverageMeter()
        train_seg_loss = AverageMeter()
        train_bn_loss = AverageMeter()
        train_sc_loss = AverageMeter()
        train_struct_loss = AverageMeter()
        train_sbti_loss = AverageMeter()

        if opt.finetune:
            params = [{"params": [param for name, param in net.named_parameters()
                                if "backbone" in name], "lr": opt.learning_rate / 10},
                    {"params": [param for name, param in net.named_parameters()
                                if "backbone" not in name], "lr": opt.learning_rate}]
            print("Using finetune for model")
        else:
            params = net.parameters()

        optimizer = torch.optim.AdamW(params, lr=opt.learning_rate, weight_decay=0.001)
        scheduler = CosOneCycle(optimizer, max_lr=opt.learning_rate, epochs=opt.epochs)
        total_bs = 16
        accumulate_iter = max(round(total_bs / opt.batch_size), 1)
        print("Accumulate_iter={} batch_size={}".format(accumulate_iter, opt.batch_size))

        curr_iter = curr_epoch * len(train_loader)
        for i, data in enumerate(train_loader):
            running_iter = curr_iter + i + 1
            imgs_A, imgs_B, labels_A, labels_B, change_gt, boundary_gt = data
            if args['gpu']:
                imgs_A = imgs_A.cuda().float()
                imgs_B = imgs_B.cuda().float()
                labels_bn = (labels_A > 0).unsqueeze(1).cuda().float()
                labels_A = labels_A.cuda().long()
                labels_B = labels_B.cuda().long()
                change_gt = change_gt.unsqueeze(1).cuda().float()
                boundary_gt = boundary_gt.unsqueeze(1).cuda().float()

            imgs_A, imgs_B = scale.scale_input((imgs_A, imgs_B))

            outs = net(imgs_A, imgs_B)

            if use_pb and len(outs) == 7:
                outputs_A, outputs_B, out_change, L_chg, L_bd, P_ref_chg, P_ref_bd = outs
                outputs_A, outputs_B, out_change, L_chg, L_bd, P_ref_chg, P_ref_bd = \
                    scale.scale_output((outputs_A, outputs_B, out_change, L_chg, L_bd, P_ref_chg, P_ref_bd))
            else:
                outs = scale.scale_output(outs)
                outputs_A, outputs_B, out_change = outs

            assert outputs_A.size()[1] == RS.num_classes

            loss_seg = criterion(outputs_A, labels_A) + criterion(outputs_B, labels_B)
            loss_bn = weighted_BCE_logits(out_change, labels_bn)
            loss_sc = criterion_sc(outputs_A[:, 1:], outputs_B[:, 1:], labels_bn)
            loss = loss_seg * 0.5 + loss_bn + loss_sc

            loss_struct_val = 0.0
            loss_sbti_val = 0.0
            loss_kd_val = 0.0
            if use_pb and len(outs) == 7:
                loss_coarse_chg = criterion_struct(L_chg, change_gt)
                loss_coarse_bd  = criterion_struct(L_bd, boundary_gt)
                loss_ref_chg    = criterion_struct(P_ref_chg, change_gt)
                loss_ref_bd     = criterion_struct(P_ref_bd, boundary_gt)

                loss_struct = (loss_coarse_chg + loss_coarse_bd) * 0.5 + \
                              lambda_chg * loss_ref_chg + lambda_bd * loss_ref_bd

                P_ref_bd_prob = torch.sigmoid(P_ref_bd.detach())
                loss_sbti = criterion_sbti(outputs_A, outputs_B, P_ref_bd_prob)

                loss = loss + loss_struct + lambda_sbti * loss_sbti
                loss_struct_val = loss_struct.item()
                loss_sbti_val = loss_sbti.item()

            if teacher_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    teacher_outs = teacher_model(imgs_A, imgs_B)
                    teacher_outs = scale.scale_output(teacher_outs)
                    if len(teacher_outs) == 7:
                        teacher_A, teacher_B, teacher_change = teacher_outs[:3]
                    else:
                        teacher_A, teacher_B, teacher_change = teacher_outs
                t = distill_temperature
                loss_kd_sem = (
                    F.kl_div(F.log_softmax(outputs_A / t, dim=1),
                             F.softmax(teacher_A / t, dim=1), reduction='batchmean') +
                    F.kl_div(F.log_softmax(outputs_B / t, dim=1),
                             F.softmax(teacher_B / t, dim=1), reduction='batchmean')
                ) * (t * t)
                loss_kd_chg = F.mse_loss(torch.sigmoid(out_change), torch.sigmoid(teacher_change))
                loss_kd = loss_kd_sem + loss_kd_chg
                loss = loss + lambda_kd * loss_kd
                loss_kd_val = loss_kd.item()

            loss.backward()
            if ((i+1) % accumulate_iter) == 0:
                optimizer.step()
                optimizer.zero_grad()

            labels_A = labels_A.cpu().detach().numpy()
            labels_B = labels_B.cpu().detach().numpy()
            outputs_A = outputs_A.cpu().detach()
            outputs_B = outputs_B.cpu().detach()
            change_mask = F.sigmoid(out_change).cpu().detach() > 0.5
            preds_A = torch.argmax(outputs_A, dim=1)
            preds_B = torch.argmax(outputs_B, dim=1)
            preds_A = (preds_A * change_mask.squeeze().long()).numpy()
            preds_B = (preds_B * change_mask.squeeze().long()).numpy()
            acc_curr_meter = AverageMeter()
            for (pred_A, pred_B, label_A, label_B) in zip(preds_A, preds_B, labels_A, labels_B):
                acc_A, valid_sum_A = accuracy(pred_A, label_A)
                acc_B, valid_sum_B = accuracy(pred_B, label_B)
                acc = (acc_A + acc_B) * 0.5
                acc_curr_meter.update(acc)
            acc_meter.update(acc_curr_meter.avg)
            train_seg_loss.update(loss_seg.cpu().detach().numpy())
            train_bn_loss.update(loss_bn.cpu().detach().numpy())
            train_sc_loss.update(loss_sc.cpu().detach().numpy())
            train_struct_loss.update(loss_struct_val)
            train_sbti_loss.update(loss_sbti_val)

            curr_time = time.time() - start

            if (i + 1) % args['print_freq'] == 0:
                print('[epoch %d] [iter %d / %d %.1fs] [lr %f] [seg %.4f bn %.4f struct %.4f sbti %.4f kd %.4f acc %.2f]' % (
                    curr_epoch, i + 1, len(train_loader), curr_time, optimizer.param_groups[0]['lr'],
                    train_seg_loss.val, train_bn_loss.val,
                    train_struct_loss.val, train_sbti_loss.val, loss_kd_val,
                    acc_meter.val * 100))
                writer.add_scalar('train seg_loss', train_seg_loss.val, running_iter)
                writer.add_scalar('train sc_loss', train_sc_loss.val, running_iter)
                writer.add_scalar('train struct_loss', train_struct_loss.val, running_iter)
                writer.add_scalar('train sbti_loss', train_sbti_loss.val, running_iter)
                writer.add_scalar('train kd_loss', loss_kd_val, running_iter)
                writer.add_scalar('train accuracy', acc_meter.val, running_iter)
                writer.add_scalar('lr', optimizer.param_groups[0]['lr'], running_iter)

        scheduler.step()

        Fscd_v, mIoU_v, Sek_v, acc_v, loss_v = validate(val_loader, net, criterion, curr_epoch)
        if acc_meter.avg > bestaccT: bestaccT = acc_meter.avg
        if Fscd_v > bestFscdV:
            bestFscdV = Fscd_v
            bestaccV = acc_v
            bestloss = loss_v
            torch.save(net.state_dict(),
                    os.path.join(args['chkpt_dir'], NET_NAME + '_%de_mIoU%.2f_Sek%.2f_Fscd%.2f_OA%.2f.pth' \
                                    % (curr_epoch, mIoU_v * 100, Sek_v * 100, Fscd_v * 100, acc_v * 100)))
        print('Total time: %.1fs Best rec: Train acc %.2f, Val Fscd %.2f acc %.2f loss %.4f' % (
        time.time() - begin_time, bestaccT * 100, bestFscdV * 100, bestaccV * 100, bestloss))
        curr_epoch += 1
        if curr_epoch >= args['epochs']:
            return

def validate(val_loader, net, criterion, curr_epoch):
    net.eval()
    torch.cuda.empty_cache()
    start = time.time()

    val_loss = AverageMeter()
    acc_meter = AverageMeter()

    preds_all = []
    labels_all = []
    for vi, data in enumerate(val_loader):
        imgs_A, imgs_B, labels_A, labels_B, _, _ = data
        if args['gpu']:
            imgs_A = imgs_A.cuda().float()
            imgs_B = imgs_B.cuda().float()
            labels_A = labels_A.cuda().long()
            labels_B = labels_B.cuda().long()

        with torch.no_grad():
            imgs_A, imgs_B = scale.scale_input((imgs_A, imgs_B))
            outs = net(imgs_A, imgs_B)
            if isinstance(outs, tuple) and len(outs) == 7:
                outputs_A, outputs_B, out_change = outs[0], outs[1], outs[2]
                outputs_A, outputs_B, out_change = \
                    scale.scale_output((outputs_A, outputs_B, out_change))
            else:
                outs = scale.scale_output(outs)
                outputs_A, outputs_B, out_change = outs

            loss_A = criterion(outputs_A, labels_A)
            loss_B = criterion(outputs_B, labels_B)
            loss = loss_A * 0.5 + loss_B * 0.5
        val_loss.update(loss.cpu().detach().numpy())

        labels_A = labels_A.cpu().detach().numpy()
        labels_B = labels_B.cpu().detach().numpy()
        outputs_A = outputs_A.cpu().detach()
        outputs_B = outputs_B.cpu().detach()
        change_mask = F.sigmoid(out_change).cpu().detach() > 0.5
        preds_A = torch.argmax(outputs_A, dim=1)
        preds_B = torch.argmax(outputs_B, dim=1)
        preds_A = (preds_A * change_mask.squeeze().long()).numpy()
        preds_B = (preds_B * change_mask.squeeze().long()).numpy()
        for (pred_A, pred_B, label_A, label_B) in zip(preds_A, preds_B, labels_A, labels_B):
            acc_A, valid_sum_A = accuracy(pred_A, label_A)
            acc_B, valid_sum_B = accuracy(pred_B, label_B)
            preds_all.append(pred_A)
            preds_all.append(pred_B)
            labels_all.append(label_A)
            labels_all.append(label_B)
            acc = (acc_A + acc_B) * 0.5
            acc_meter.update(acc)

        if curr_epoch % args['predict_step'] == 0 and vi == 0:
            pred_A_color = RS.Index2Color(preds_A[0])
            pred_B_color = RS.Index2Color(preds_B[0])
            io.imsave(os.path.join(args['pred_dir'], NET_NAME + '_A.png'), pred_A_color)
            io.imsave(os.path.join(args['pred_dir'], NET_NAME + '_B.png'), pred_B_color)
            print('Prediction saved!')

    Fscd, IoU_mean, Sek = SCDD_eval_all(preds_all, labels_all, RS.num_classes)

    curr_time = time.time() - start
    print('%.1fs Val loss: %.2f Fscd: %.2f IoU: %.2f Sek: %.2f Accuracy: %.2f'\
    %(curr_time, val_loss.average(), Fscd*100, IoU_mean*100, Sek*100, acc_meter.average()*100))

    writer.add_scalar('val_loss', val_loss.average(), curr_epoch)
    writer.add_scalar('val_Fscd', Fscd, curr_epoch)
    writer.add_scalar('val_Accuracy', acc_meter.average(), curr_epoch)

    return Fscd, IoU_mean, Sek, acc_meter.avg, val_loss.avg


def freeze_model(model):
    for param in model.parameters():
        param.requires_grad = False
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def adjust_lr(optimizer, curr_iter, all_iter, init_lr=args['lr']):
    scale_running_lr = ((1. - float(curr_iter) / all_iter) ** args['lr_decay_power'])
    running_lr = init_lr * scale_running_lr

    for param_group in optimizer.param_groups:
        param_group['lr'] = running_lr


if __name__ == '__main__':
    parser = argparse.ArgumentParser('PB-SAM Training')
    parser.add_argument("--backbone", type=str, default="msam_96")
    parser.add_argument("--neck", type=str, default="fpn+drop")
    parser.add_argument("--head", type=str, default="fcn")
    parser.add_argument("--loss", type=str, default="bce+dice")
    parser.add_argument("--pretrain", type=str, default="")
    parser.add_argument("--cuda", type=str, default="0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.00035)
    parser.add_argument("--dual-label", type=str2bool, default=False)
    parser.add_argument("--finetune", type=str2bool, default=True)
    parser.add_argument("--resume", type=str, default="", help="checkpoint path or 'latest'")

    # PB-SAM config
    parser.add_argument("--use-pb", type=str2bool, default=True)
    parser.add_argument("--model-variant", type=str, default="v5",
                        choices=["v0", "v1", "v2", "v3", "v4", "v5", "v6"],
                        help="Paper configuration uses v5; v0 keeps the original heavier PB-SAM")
    parser.add_argument("--use-moat", type=str2bool, default=None,
                        help="Override MOAT usage. Default: True for v0, False for v1+")
    parser.add_argument("--light-prior", type=str2bool, default=None,
                        help="Override lightweight shared structural prior head")
    parser.add_argument("--share-prompt-projection", type=str2bool, default=None,
                        help="Override shared dense prompt projection")
    parser.add_argument("--prompt-dim", type=int, default=None,
                        help="Dense prompt channel dimension. Default: 256 for v0-v2, 128 for v3+")
    parser.add_argument("--refiner-dim", type=int, default=None,
                        help="Structural refiner hidden dimension. Default follows prompt dim")
    parser.add_argument("--refiner-lightweight", type=str2bool, default=None,
                        help="Use depthwise separable fusion in the structural refiner")
    parser.add_argument("--interaction-stride", type=int, default=None,
                        help="Run cross-temporal interaction at lower resolution. Default: 1 for v0-v3, 2 for v4+")
    parser.add_argument("--depthwise-interaction", type=str2bool, default=None,
                        help="Use depthwise local aggregation before low-resolution interaction")
    parser.add_argument("--semantic-decoder", type=str, default=None, choices=["afpn", "light"],
                        help="Semantic decoder type. Default: afpn for v0-v4, light for v5+")
    parser.add_argument("--light-head", type=str2bool, default=None,
                        help="Use depthwise separable FCN heads")
    parser.add_argument("--balanced-change-neck", type=str, default=None,
                        help="Use medium-width binary-change FPN. Default: True for v5+")
    parser.add_argument("--light-change-neck", type=str, default=None,
                        help="Also replace binary-change FPN with lightweight FPN")
    parser.add_argument("--teacher-ckpt", type=str, default="",
                        help="Optional V0 teacher checkpoint for PB-SAM-F distillation")
    parser.add_argument("--distill-weight", type=float, default=0.0,
                        help="Knowledge distillation loss weight. 0 disables distillation")
    parser.add_argument("--distill-temperature", type=float, default=4.0)
    parser.add_argument("--lambda-chg", type=float, default=1.0)
    parser.add_argument("--lambda-bd", type=float, default=1.0)
    parser.add_argument("--lambda-sbti", type=float, default=0.5)
    parser.add_argument("--num-classes", type=int, default=7, help="Number of classes for SECOND")

    opt = parser.parse_args()

    main(opt)
