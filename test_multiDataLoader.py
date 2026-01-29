import os
import random
import warnings
import torch
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
from collections import OrderedDict

from utils.metric_func import *
from utils.util_func import *

from tqdm import tqdm
from config import args as args_config
from model_list import import_model

warnings.filterwarnings('ignore')

args = args_config
best_mae = 100.0

def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus[0])

    if args.data_name == 'NYU':
        from data.nyu import NYU as NYU_Dataset
        args.patch_height, args.patch_width = 240, 320
        args.max_depth = 10.0
        args.split_json = './data/data_split/nyu.json'
        target_vals = convert_str_to_num(args.nyu_val_samples, 'int')
        val_datasets = [NYU_Dataset(args, 'test', num_sample_test=v) for v in target_vals]
        print('Dataset is NYU')
        num_sparse_dep = args.num_sample

    elif args.data_name == 'KITTIDC':
        from data.kittidc import KITTIDC as KITTI_dataset
        args.patch_height, args.patch_width = 352, 1216 # 240, 1216
        args.max_depth = 150.0
        args.split_json = './data/data_split/kitti_dc.json'
        args.kitti_val_lidars = '64' # 64-line is full data
        target_vals = convert_str_to_num(args.kitti_val_lidars, 'int')
        val_datasets = [KITTI_dataset(args, 'test', num_lidars_test=v) for v in target_vals]
        print('Dataset is KITTI')
        num_sparse_dep = args.lidar_lines

    elif args.data_name == 'VOID':
        from data.void import VOID
        args.nyu_val_samples = str(args.void_sparsity)
        target_vals = convert_str_to_num(args.nyu_val_samples, 'int')
        dataset = VOID(args, 'test')
        val_datasets = [dataset]
        num_sparse_dep = args.num_sample
        print('Dataset is VOID')

    elif args.data_name == 'SUNRGBD':
        from data.sun_rgbd import SUN_RGBD
        args.split_json = './data/data_split/allsplit.mat'
        args.max_depth = 10.0
        target_vals = convert_str_to_num(args.nyu_val_samples, 'int')
        val_datasets = [SUN_RGBD(args, 'test', num_sample_test=v) for v in target_vals]
        num_sparse_dep = args.num_sample
        print('Dataset is SUNRGBD')

    elif args.data_name == 'IPAD':
        from data.ipad import iPad as IPAD_dataset
        args.max_depth = 10.0
        target_vals = convert_str_to_num(args.nyu_val_samples, 'int')
        val_datasets = [IPAD_dataset(args, 'test', num_sample_test=v) for v in target_vals]
        print('[IPAD Dataset] Split: {} | MaxDepth: {} | H,W: {},{} | Num Sample: {}'.format(args.split_json, args.max_depth, args.patch_height, args.patch_width, args.num_sample))
        num_sparse_dep = args.num_sample
        print('Dataset is IPAD')

    elif args.data_name == 'NUSCENE':
        from data.nuscene import NUSCENE
        args.max_depth = 80.0
        dataset = NUSCENE(args, 'test')
        target_vals = convert_str_to_num(args.kitti_val_lidars, 'int')
        val_datasets = [dataset]
        num_sparse_dep = args.num_sample
        print('Dataset is NUSCENE')

    elif args.data_name == 'WaterScenes':
        from data.waterscenes import WaterScenes
        args.max_depth = 255.0
        target_vals = [30, 50, 70] # 输入随机采样率
        val_datasets = [WaterScenes(args, 'test', num_sample_test=v) for v in target_vals]
        num_sparse_dep = args.num_sample
        print('Dataset is WaterScenes')

    elif args.data_name == 'USVInland':
        from data.usvinland import USVInland
        args.patch_height, args.patch_width = 320, 640
        args.max_depth = 192.0 # max_disp
        target_vals = [10] # 1, 5, 10
        val_datasets = [USVInland(args, 'test', num_sample_test=v, list_filename='./data/data_split/usvinland_val_'+str(args.kfold)+'.txt') for v in target_vals]
        num_sparse_dep = args.lidar_lines
        print('Dataset is USVInland')

    else:
        print("Please Choice Dataset !!")
        raise NotImplementedError

    if args.use_raw_depth_as_input:
        target_vals = [100]
        val_datasets = val_datasets[0:1]

    model = import_model(args)
    print(f"Parameter Count: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} / {sum(p.numel() for p in model.parameters()):,}")
    args.num_sparse_dep = num_sparse_dep

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.pretrain is not None:
        print("Pretrain Paramter Path:", args.pretrain)
        checkpoint = torch.load(args.pretrain)
        try:
            loaded_state_dict = checkpoint['state_dict']
        except:
            loaded_state_dict = checkpoint
        new_state_dict = OrderedDict()
        for n, v in loaded_state_dict.items():
            name = n.replace("module.", "")
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=False)
        print('Load pretrained weight')

    model = model.cuda()
    print('MaxDepth: {} | H,W: {},{}'.format(args.max_depth, args.patch_height, args.patch_width))

    if args.visualization:
        args.save_dir = './save/{}'.format(args.data_name)
        print("Save directory: ", args.save_dir)
        os.makedirs(args.save_dir, exist_ok=True)
        os.system("chmod -R 777 {}".format(args.save_dir))
        from utils import visualize
        visual = visualize.visualize(args)
    else:
        visual = None

    test_loaders = [torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=2, pin_memory=False, drop_last=False) for val_dataset in val_datasets]

    avg_metrics = []
    for task in ['DC', 'MDE']:
        avg_metric = {
            'MAE': AverageMeter('AVG_MAE', ':6.4f'),
            'MSE': AverageMeter('AVG_MSE', ':6.4f'),
            'RMSE': AverageMeter('AVG_RMSE', ':6.4f'),
            'RMSElog': AverageMeter('AVG_RMSElog', ':6.4f'),
            'Log10': AverageMeter('AVG_Log10', ':6.4f'),
            'SiLog': AverageMeter('AVG_SiLog', ':6.4f'),
            'AbsRel': AverageMeter('AVG_AbsRel', ':6.4f'),
            'SqRel': AverageMeter('AVG_SqRel', ':6.4f'),
            'DELTA1.02': AverageMeter('AVG_DELTA1.02', ':6.4f'),
            'DELTA1.05': AverageMeter('AVG_DELTA1.05', ':6.4f'),
            'DELTA1.10': AverageMeter('AVG_DELTA1.10', ':6.4f'),
            'DELTA1.25': AverageMeter('AVG_DELTA1.25', ':6.4f'),
            'DELTA1.25^2': AverageMeter('AVG_DELTA1.25^2', ':6.4f'),
            'DELTA1.25^3': AverageMeter('AVG_DELTA1.25^3', ':6.4f'),
            'Error1': AverageMeter('Error1', ':6.4f'),
            'Error2': AverageMeter('Error2', ':6.4f'),
            'Error3': AverageMeter('Error3', ':6.4f'),
            'D1': AverageMeter('D1', ':6.4f')
        }
        avg_metrics.append(avg_metric)
    dc_avg_metric = avg_metrics[0]
    mde_avg_metric = avg_metrics[1]

    print('\n\n=== Arguments ===')
    cnt = 0
    for key in sorted(vars(args)):
        print(key, ':',  getattr(args, key), end='  |  ')
        cnt += 1
        if (cnt + 1) % 5 == 0:
            print('')
    print('\n')

    for target_val, test_loader in zip(target_vals, test_loaders):
        test_dc_metric, test_mde_metric = test(test_loader, model, args, visual, target_val)

        for key, val in test_dc_metric.items():
            dc_avg_metric[key].update(val)
        for key, val in test_mde_metric.items():
            mde_avg_metric[key].update(val)

    print("\nTest for various Sampels/Lidars:", target_vals, end="")
    for i in range(len(target_vals)):
        print("\nTarget Sample {:d}: ".format(target_vals[i]))

        print("DC  Metric:", end=" ")
        for key, val in dc_avg_metric.items():
            print(' {}:{:8.4f}/'.format(key, val.list[i]), end="")

        print("\nMDE Metric:", end=" ")
        for key, val in mde_avg_metric.items():
            print(' {}:{:8.4f}/'.format(key, val.list[i]), end="")

    print("\n[DC  Avg Metric:", end="")
    for key, val in dc_avg_metric.items():
        print(" {}:{:8.4f}/".format(key, val.avg), end="")
    print("]\n[MDE Avg Metric:", end="")
    for key, val in mde_avg_metric.items():
        print(" {}:{:8.4f}/".format(key, val.avg), end="")
    print("]\n")

def test(test_loader, model, args, visual, target_sample):
    metrics = []
    for task in ['DC', 'MDE']:
        metric = {
            'MAE': AverageMeter('MAE', ':.4f'),
            'MSE': AverageMeter('MSE', ':.4f'),
            'RMSE': AverageMeter('RMSE', ':.4f'),
            'RMSElog': AverageMeter('RMSElog', ':.4f'),
            'Log10': AverageMeter('Log10', ':.4f'),
            'SiLog': AverageMeter('SiLog', ':.4f'),
            'AbsRel': AverageMeter('AbsRel', ':.4f'),
            'SqRel': AverageMeter('SqRel', ':.4f'),
            'DELTA1.02': AverageMeter('DELTA1.02', ':.4f'),
            'DELTA1.05': AverageMeter('DELTA1.05', ':.4f'),
            'DELTA1.10': AverageMeter('DELTA1.10', ':.4f'),
            'DELTA1.25': AverageMeter('DELTA1.25', ':.4f'),
            'DELTA1.25^2': AverageMeter('DELTA1.25^2', ':.4f'),
            'DELTA1.25^3': AverageMeter('DELTA1.25^3', ':.4f'),
            'Error1': AverageMeter('Error1', ':.4f'),
            'Error2': AverageMeter('Error2', ':.4f'),
            'Error3': AverageMeter('Error3', ':.4f'),
            'D1': AverageMeter('D1', ':.4f')
        }
        metrics.append(metric)
    dc_metric = metrics[0]
    mde_metric = metrics[1]

    model.eval()
    pbar = tqdm(total=len(test_loader))

    with torch.no_grad():
        for i, sample in enumerate(test_loader):
            if args.visualization and i >= 20: break #@@

            fn = sample['fn'][0] if 'fn' in sample else i

            sample = {key: val.to('cuda') for key, val in sample.items() if val is not None and key != 'fn'}
            output = model(sample)

            output = {
                k: v.to(torch.float32) if not isinstance(v, list) and v is not None else v
                for k, v in output.items()
            }

            if 'gt' in sample:
                # if args.data_name == 'KITTIDC': #@@
                if output['rel'] is not None: sample['fit'] = output['rel'].clone()

                if target_sample==0:
                    dc_result, mde_result = eval_metric3(sample, output['pred_init'], args)
                else:
                    dc_result, mde_result = eval_metric3(sample, output['pred'], args)

                for key, val in dc_result.items():
                    dc_metric[key].update(val, sample['gt'].size(0))
                for key, val in mde_result.items():
                    mde_metric[key].update(val, sample['gt'].size(0))

            if args.visualization:
                visual.data_put(sample, output)
                path_ = os.path.join(args.save_dir,'sample_{:04d}'.format(target_sample))
                os.makedirs(path_, exist_ok=True)

                if args.model_name == 'DepthAnythingLSF':
                    visual.depth(type='pred', idx=fn, path_to_save=path_, save_grey=True)
                    visual.depth(type='initial', idx=fn, path_to_save=path_, save_grey=True)
                    visual.depth(type='gt', idx=fn, path_to_save=path_)
                    visual.RGB(idx=fn, path_to_save=path_)
                elif args.model_name == 'XFeatMatch':
                    visual.depth(type='pred', idx=fn, path_to_save=path_, save_grey=True)
                    # visual.depth(type='gt', idx=fn, path_to_save=path_)
                    # visual.RGB(idx=fn, path_to_save=path_)

                elif args.data_name == 'IPAD':
                    visual.save_all_nyu_gt_sparse_rgb_errormap(idx=i, path_to_save=path_)
                elif args.data_name == 'NUSCENE':
                    visual.save_all_kitti_gt_sparse_rgb_errormap(idx=i, path_to_save=path_)
                    visual.depth(type='pred', idx=i, path_to_save=path_)
                    visual.depth(type='sparse', idx=i, path_to_save=path_)
                    visual.RGB(idx=i, path_to_save=path_)
                elif args.data_name == 'KITTIDC':
                    visual.depth(type='sparse', idx=fn, path_to_save=path_)
                    # visual.depth(type='gt', idx=fn, path_to_save=path_)
                    visual.depth(type='pred', idx=fn, path_to_save=path_)
                    visual.depth(type='initial', idx=fn, path_to_save=path_)
                    visual.depth(type='inter', idx=fn, path_to_save=path_)
                    visual.RGB(idx=fn, path_to_save=path_)
                    # visual.depth_pred(type='pred', idx=fn, path_to_save=path_)
                elif args.data_name == 'WaterScenes':
                    # visual.depth(type='sparse', idx=fn, path_to_save=path_)
                    visual.depth(type='gt', idx=fn, path_to_save=path_)
                    # visual.depth(type='rel', idx=fn, path_to_save=path_)
                    # visual.depth(type='fit', idx=fn, path_to_save=path_)
                    visual.depth(type='pred', idx=fn, path_to_save=path_)
                    visual.depth(type='initial', idx=fn, path_to_save=path_)
                    visual.depth(type='inter', idx=fn, path_to_save=path_)
                    visual.RGB(idx=fn, path_to_save=path_)
                elif args.data_name == 'USVInland':
                    # visual.depth(type='sparse', idx=fn, path_to_save=path_)
                    visual.depth(type='gt', idx=fn, path_to_save=path_)
                    # visual.depth(type='rel', idx=fn, path_to_save=path_)
                    # visual.depth(type='fit', idx=fn, path_to_save=path_)
                    visual.depth(type='pred', idx=fn, path_to_save=path_)
                    visual.depth(type='initial', idx=fn, path_to_save=path_)
                    # visual.depth(type='inter', idx=fn, path_to_save=path_)
                    visual.RGB(idx=fn, path_to_save=path_)

            if args.use_raw_depth_as_input:
                error_str = '[{}] #:{} | '.format('Test', 'raw')
            else:
                error_str = '[{}] #:{:3d} | '.format('Test', int(target_sample))

            pbar.set_description(error_str)
            pbar.update(test_loader.batch_size)

        if args.use_raw_depth_as_input:
            error_str_new = '[{}] #:{} | DC: MAE/RMSE/DELTA1.25: {:.4f}/{:.4f}/{:.4f} | MDE: RMSElog/Log10/SiLog: {:.4f}/{:.4f}/{:.4f}'.format( \
                'Test', 'raw', dc_metric['MAE'].avg, dc_metric['RMSE'].avg, dc_metric['DELTA1.25'].avg, mde_metric['RMSElog'].avg, mde_metric['Log10'].avg, mde_metric['SiLog'].avg)
        else:
            error_str_new = '[{}] #:{:3d} | DC: MAE/RMSE/DELTA1.25: {:.4f}/{:.4f}/{:.4f} | MDE: RMSElog/Log10/SiLog: {:.4f}/{:.4f}/{:.4f}'.format( \
                'Test', int(target_sample), dc_metric['MAE'].avg, dc_metric['RMSE'].avg, dc_metric['DELTA1.25'].avg, mde_metric['RMSElog'].avg, mde_metric['Log10'].avg, mde_metric['SiLog'].avg)

        pbar.set_description(error_str_new)
        pbar.close()

    for key, val in dc_metric.items():
        dc_metric[key] = val.avg
    for key, val in mde_metric.items():
        mde_metric[key] = val.avg

    return dc_metric, mde_metric

if __name__ == '__main__':
    main()
