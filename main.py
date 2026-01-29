import csv
import os
import random
import time
import json
from tqdm import tqdm
import warnings
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
from collections import OrderedDict

from utils.util_func import *
from utils.metric_func import *

from config import args as args_config
from model_list import import_model

warnings.filterwarnings('ignore')

args = args_config
best_mae = 100.0
fieldnames = ['epoch', 'loss', 'mae', 'rmse', 'delta_125_1', 'rmse_log', 'log10', 'silog']

def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    # args.workers=24*len(convert_str_to_num(args.gpus,'int'))

    current_time = time.strftime('%y%m%d_%H%M%S')
    args.save_dir = './logs/train/{}/{}_{}_{}'.format(args.data_name, current_time, args.model_name, args.save)
    os.makedirs(args.save_dir, exist_ok=True)
    print('Everything related to this model will be stored here {}'.format(args.save_dir))

    with open(args.save_dir + '/train.csv', 'w') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
    with open(args.save_dir + '/val.csv', 'w') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

    args.num_gpu = torch.cuda.device_count()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')
    else:
        cudnn.benchmark = True
        current_seed = torch.initial_seed()
        print("The current initial seed is", current_seed)

    main_worker(args)

def main_worker(args):
    global best_mae
    best_mae = 100.0
    args.num_images_seen = 0

    if args.data_name == 'NYU':
        from data.nyu import NYU as NYU_Dataset
        args.max_depth = 10.0
        args.split_json = './data/data_split/nyu.json'
        train_dataset = NYU_Dataset(args, 'train')
        target_vals = convert_str_to_num(args.nyu_val_samples, 'int')
        val_datasets = [NYU_Dataset(args, 'test', num_sample_test=v) for v in target_vals]
        print('Dataset is NYU')

    elif args.data_name == 'KITTIDC':
        from data.kittidc import KITTIDC as KITTI_dataset
        args.max_depth = 150.0
        args.split_json = './data/data_split/kitti_dc.json'
        train_dataset = KITTI_dataset(args, 'train')
        args.kitti_val_lidars = '64' # 64-line is full data
        target_vals = convert_str_to_num(args.kitti_val_lidars, 'int')
        args.top_crop = 0
        args.patch_height, args.patch_width = 352, 1216
        val_datasets = [KITTI_dataset(args, 'val', num_lidars_test=v) for v in target_vals]
        print('Dataset is KITTI')

    elif args.data_name == 'WaterScenes':
        from data.waterscenes import WaterScenes as WaterScenes_dataset
        args.max_depth = 255.0
        train_dataset = WaterScenes_dataset(args, 'train')
        # target_vals = [30, 50, 70] # 输入随机采样率
        target_vals = [70] # 输入随机采样率
        val_datasets = [WaterScenes_dataset(args, 'val', num_sample_test=v) for v in target_vals]
        print('Dataset is WaterScenes')

    elif args.data_name == 'USVInland':
        from data.usvinland import USVInland as USVInland_dataset
        args.max_depth = 192.0 # max_disp
        train_dataset = USVInland_dataset(args, 'train', list_filename='./data/data_split/usvinland_train_'+str(args.kfold)+'.txt')
        target_vals = [1] # 1, 5, 10
        val_datasets = [USVInland_dataset(args, 'val', num_sample_test=v, list_filename='./data/data_split/usvinland_val_'+str(args.kfold)+'.txt') for v in target_vals]
        print('Dataset is USVInland')

    else:
        print("Please Choice Dataset !!")
        raise NotImplementedError

    model = import_model(args)
    print(f"Parameter Count: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} / {sum(p.numel() for p in model.parameters()):,}")

    model = torch.nn.DataParallel(model)
    model.cuda()

    if args.loss == 'L1L2':
        from loss.l1l2 import L1L2
        criterion = L1L2(args).cuda(args.gpus)

    elif args.loss == 'SILog_L1L2':
        from loss.siLog_l1l12 import Loss as SILog_L1L2
        criterion = SILog_L1L2(args).cuda(args.gpus)

    elif args.loss == 'DeepL1L2':
        from loss.l1l2 import DeepL1L2
        criterion = DeepL1L2(args).cuda(args.gpus)

    elif args.loss == 'DeepL2':
        from loss.l1l2 import DeepL2
        criterion = DeepL2(args).cuda(args.gpus)

    elif args.loss == 'LSG':
        from loss.l1l2_ssigm import LSG
        criterion = LSG(args).cuda(args.gpus)

    elif args.loss == 'StaticLSG':
        from loss.l1l2_ssigm import StaticLSG
        criterion = StaticLSG(args).cuda(args.gpus)

    elif args.loss == 'DeepLSG':
        from loss.l1l2_ssigm import DeepLSG
        criterion = DeepLSG(args).cuda(args.gpus)

    elif args.loss == 'DeepStaticLSG':
        from loss.l1l2_ssigm import DeepStaticLSG
        criterion = DeepStaticLSG(args).cuda(args.gpus)

    else:
        raise NotImplementedError("Loss Check")

    trainable = filter(lambda x: x.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(trainable, args.lr, betas=args.betas, eps=args.epsilon, weight_decay=args.weight_decay)

    scaler = torch.amp.GradScaler('cuda') if args.amp else None # 混合精度加速

    calculator = LRFactor(args)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, calculator.get_factor, verbose=False)

    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume)
            model.load_state_dict(checkpoint['state_dict'], strict=False)
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            args.start_epoch = int(checkpoint['epoch'])
            print("=> loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    if args.pretrain is not None:
        print("Pretrain Paramter Path:", args.pretrain)
        checkpoint = torch.load(args.pretrain)
        try:
            loaded_state_dict = checkpoint['state_dict']
        except:
            loaded_state_dict = checkpoint
        new_state_dict = OrderedDict()
        for n, v in loaded_state_dict.items():
            name = "module."+n.replace("module.", "")
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=False)

        print('Load pretrained weight')

    model = model.cuda()

    train_sampler = None
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.workers, persistent_workers=True, pin_memory=False, prefetch_factor=4, sampler=train_sampler, drop_last=True)
    args.val_batch_size, args.val_workers = args.batch_size, args.workers # 1, 2
    val_loaders = [torch.utils.data.DataLoader(
        val_dataset, batch_size=args.val_batch_size, shuffle=False, timeout=60,
        num_workers=args.val_workers, pin_memory=False, drop_last=False) for val_dataset in val_datasets]

    print('\n\n=== Arguments ===')
    cnt = 0
    for key in sorted(vars(args)):
        print(key, ':',  getattr(args, key), end='  |  ')
        cnt += 1
        if (cnt + 1) % 5 == 0:
            print('')
    print('\n')
    with open(args.save_dir + '/args.json', 'w') as args_json:
        json.dump(args.__dict__, args_json, indent=4)

    for epoch in range(args.start_epoch, args.epochs):
        train_loss, train_dc_metrics, train_mde_metrics = train(train_loader, model, criterion, optimizer, scheduler, scaler, epoch, args)

        train_mae, train_rmse, train_delta_1 = train_dc_metrics
        train_rmse_log, train_log10, train_silog = train_mde_metrics

        # DC指标，使用gt计算
        avg_mae = AverageMeter('avg_mae', ':6.3f')
        avg_rmse = AverageMeter('avg_rmse', ':6.3f')
        avg_delta_1 = AverageMeter('avg_delta_1', ':6.3f')

        # MDE指标，使用相对深度计算
        avg_rmse_log = AverageMeter('avg_rmse_log', ':6.3f')
        avg_log10 = AverageMeter('avg_log10', ':6.3f')
        avg_silog = AverageMeter('avg_silog', ':6.3f')

        for target_val, val_loader in zip(target_vals, val_loaders):
            val_loss, val_dc_metrics, val_mde_metrics = validate(val_loader, model, criterion, epoch, args)

            val_mae, val_rmse, val_delta_1 = val_dc_metrics
            val_rmse_log, val_log10, val_silog = val_mde_metrics
            print("Target Sampel {:d} | DC:{:2.3f}/{:2.3f}/{:2.3f} | MDE:{:2.3f}/{:2.3f}/{:2.3f}".format(target_val, val_mae, val_rmse, val_delta_1, val_rmse_log, val_log10, val_silog))

            avg_mae.update(val_mae)
            avg_rmse.update(val_rmse)
            avg_delta_1.update(val_delta_1)

            avg_rmse_log.update(val_rmse_log)
            avg_log10.update(val_log10)
            avg_silog.update(val_silog)

        print("Test for various Sampels/Lidars", target_vals, "| MAE/RMSE/DELTA1 {:2.3f}/{:2.3f}/{:2.3f} | RMSElog/Log10/SiLog {:2.3f}/{:2.3f}/{:2.3f}".format( \
            avg_mae.avg, avg_rmse.avg, avg_delta_1.avg, avg_rmse_log.avg, avg_log10.avg, avg_silog.avg))

        total_val_mae = avg_mae.avg
        total_val_rmse = avg_rmse.avg
        total_val_delta_1 = avg_delta_1.avg

        total_val_rmse_log = avg_rmse_log.avg
        total_val_log10 = avg_log10.avg
        total_val_silog = avg_silog.avg

        is_best = total_val_mae < best_mae
        best_mae = min(total_val_mae, best_mae)

        scheduler.step()

        with open(args.save_dir + '/train.csv', 'a') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writerow({
                'epoch': epoch,
                'loss': train_loss,
                'mae': train_mae.item(), # DC指标
                'rmse': train_rmse.item(), # DC指标
                'delta_125_1': train_delta_1.item(), # DC指标
                'rmse_log': train_rmse_log.item(), # MDE指标
                'log10': train_log10.item(), # MDE指标
                'silog': train_silog.item() # MDE指标
            })

        with open(args.save_dir + '/val.csv', 'a') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writerow({
                'epoch': epoch,
                'loss': 0,
                'mae': total_val_mae.item(), # DC指标
                'rmse': total_val_rmse.item(), # DC指标
                'delta_125_1': total_val_delta_1.item(), # DC指标
                'rmse_log': total_val_rmse_log.item(), # MDE指标
                'log10': total_val_log10.item(), # MDE指标
                'silog': total_val_silog.item() # MDE指标
            })

        state_dict = model.state_dict()
        if is_best:
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': state_dict,
                'best_mae': best_mae,
                'optimizer' : optimizer.state_dict(),
                'scheduler' : scheduler.state_dict(),
            }, is_best, 'checkpoint_{:04d}.pth.tar'.format(epoch), args.save_dir)

def train(train_loader, model, criterion, optimizer, scheduler, scaler, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4f')

    # DC指标，使用gt计算
    mae = AverageMeter('MAE', ':.4f')
    rmse = AverageMeter('RMSE', ':.4f')
    delta_1 = AverageMeter('DELTA1.25', ':.4f')

    # MDE指标，使用相对深度计算
    rmse_log = AverageMeter('RMSElog', ':.4f')
    log10 = AverageMeter('log10', ':.4f')
    silog = AverageMeter('SiLog', ':.4f')

    model.train()
    end = time.time()
    pbar = tqdm(total=len(train_loader) * args.batch_size)

    for i, sample in enumerate(train_loader):
        data_time.update(time.time() - end)

        sample = {key: val.cuda() for key, val in sample.items() if val is not None and key != 'fn'}
        args.num_images_seen += len(sample['rgb'])

        if args.amp:
            with torch.amp.autocast('cuda'):
                output = model(sample)
        else:
            output = model(sample)

        if torch.isnan(output['pred']).any():
            print("\nNaN detected in predictions, skip...")
            # sys.exit()

        else:
            output = {
                k: v.to(torch.float32) if not isinstance(v, list) and v is not None else v
                for k, v in output.items()
            }

            # if args.data_name == 'KITTIDC': #@@
            if output['rel'] is not None: sample['fit'] = output['rel'].clone()

            with torch.amp.autocast('cuda', enabled=False):
                loss = criterion(output, sample)

            losses.update(loss.item(), sample['gt'].size(0))

            mae_result = mae_eval(sample, output['pred'])
            mae.update(mae_result, sample['gt'].size(0))

            rmse_result = rmse_eval(sample, output['pred'])
            rmse.update(rmse_result, sample['gt'].size(0))

            delta_1_result = delta_1_eval(sample, output['pred'])
            delta_1.update(delta_1_result, sample['gt'].size(0))

            rmse_log_result = rmse_log_eval(sample, output['pred'])
            rmse_log.update(rmse_log_result, sample['fit'].size(0))

            log10_result = log10_eval(sample, output['pred'])
            log10.update(log10_result, sample['fit'].size(0))

            silog_result = silog_eval(sample, output['pred'])
            silog.update(silog_result, sample['fit'].size(0))

            if not args.amp: loss.backward()

            # 混合精度加速，使用amp进行梯度缩放
            if args.amp: scaler.scale(loss).backward()

            if (i + 1) % args.accum_steps == 0: # 梯度累积，每x小批次参数更新
                if args.use_grad_clip: # 梯度裁剪
                    if args.amp:
                        scaler.unscale_(optimizer)  # 在裁剪之前需要先取消缩放
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_norm)

                if args.amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

        batch_time.update(time.time() - end)
        end = time.time()

        current_time = time.strftime('%y%m%d@%H:%M:%S')
        error_str = '{:<5s} {} | {} | Loss = {:.4f}'.format('Train', epoch, current_time, losses.avg)
        pbar.set_description(error_str)
        pbar.update(train_loader.batch_size)
    pbar.close()

    dc_metrics = [mae.avg, rmse.avg, delta_1.avg]
    mde_metrics = [rmse_log.avg, log10.avg, silog.avg]

    return losses.avg, dc_metrics, mde_metrics

def validate(val_loader, model, criterion, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')

    # DC指标，使用gt计算
    mae = AverageMeter('MAE', ':.4f')
    rmse = AverageMeter('RMSE', ':.4f')
    delta_1 = AverageMeter('DELTA1.25', ':.4f')

    # MDE指标，使用相对深度计算
    rmse_log = AverageMeter('RMSElog', ':.4f')
    log10 = AverageMeter('log10', ':.4f')
    silog = AverageMeter('SiLog', ':.4f')

    model.eval()
    pbar = tqdm(total=len(val_loader) * args.val_batch_size)

    with torch.no_grad():
        end = time.time()
        for i, sample in enumerate(val_loader):
            sample = {key: val.cuda() for key, val in sample.items() if val is not None and key != 'fn'}

            output = model(sample)

            output = {
                k: v.to(torch.float32) if not isinstance(v, list) and v is not None else v
                for k, v in output.items()
            }

            # if args.data_name == 'KITTIDC': #@@
            if output['rel'] is not None: sample['fit'] = output['rel'].clone()

            loss = criterion(output, sample)

            losses.update(loss.item(), sample['gt'].size(0))

            mae_result = mae_eval(sample, output['pred'])
            mae.update(mae_result, sample['gt'].size(0))

            rmse_result = rmse_eval(sample, output['pred'])
            rmse.update(rmse_result, sample['gt'].size(0))

            delta_1_result = delta_1_eval(sample, output['pred'])
            delta_1.update(delta_1_result, sample['gt'].size(0))

            rmse_log_result = rmse_log_eval(sample, output['pred'])
            rmse_log.update(rmse_log_result, sample['fit'].size(0))

            log10_result = log10_eval(sample, output['pred'])
            log10.update(log10_result, sample['fit'].size(0))

            silog_result = silog_eval(sample, output['pred'])
            silog.update(silog_result, sample['fit'].size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            current_time = time.strftime('%y%m%d@%H:%M:%S')
            error_str = '{:<5s} {} | {} | Loss = {:.4f}'.format('Validate', epoch, current_time, losses.avg)
            pbar.set_description(error_str)
            pbar.update(val_loader.batch_size)

    dc_metrics = [mae.avg, rmse.avg, delta_1.avg]
    mde_metrics = [rmse_log.avg, log10.avg, silog.avg]

    return losses.avg, dc_metrics, mde_metrics

if __name__ == '__main__':
    main()
