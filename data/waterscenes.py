import logging
logging.basicConfig(level=logging.ERROR)

import os
import shutil
import time
import warnings
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
from utils.config import sys_root, backup_root
from data.NNfill import fill_in_fast

warnings.filterwarnings("ignore", category=UserWarning)

class BaseDataset(Dataset):
    def __init__(self, args, mode):
        self.args = args
        self.mode = mode
        self.ipfill = fill_in_fast

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass

    class ToNumpy:
        def __call__(self, sample):
            return np.array(sample)

def restore_from_backup(path):
    backup_path = path.replace(sys_root, backup_root)

    try:
        shutil.copy2(backup_path, path)
        time.sleep(0.3)
        print(f"Successfully restored {path} from {backup_path}")
    except Exception as e:
        # print(f"Failed to restore {path} from {backup_path}: {str(e)}", flush=True)
        logging.error(f"Failed to restore {path} from {backup_path}: {str(e)}")
        raise e

def read_depth(path, max_retries=2):
    for attempt in range(max_retries):
        try:
            with Image.open(path).convert('L') as img:
                depth = np.array(img.copy(), dtype=np.float32)
            return Image.fromarray(depth, mode='F')
        except Exception as e:
            print(f"Attempt {attempt + 1} failed for {path}: {str(e)}")

            restore_from_backup(path)

            try:
                with Image.open(path).convert('L') as img:
                    depth = np.array(img.copy(), dtype=np.float32)
                return Image.fromarray(depth, mode='F')
            except Exception as e:
                # print(f"Still cannot load after restoration: {path}", flush=True)
                logging.error(f"Still cannot load after restoration: {path}")

                if attempt == max_retries - 1:
                    raise e

            time.sleep(0.1)

def read_img(path, max_retries=2):
    for attempt in range(max_retries):
        try:
            with Image.open(path) as img:
                rgb = img.copy()
            return rgb
        except Exception as e:
            print(f"Attempt {attempt + 1} failed for {path}: {str(e)}")

            restore_from_backup(path)

            try:
                with Image.open(path) as img:
                    rgb = img.copy()
                return rgb
            except Exception as e:
                # print(f"Still cannot load after restoration: {path}", flush=True)
                logging.error(f"Still cannot load after restoration: {path}")

                if attempt == max_retries - 1:
                    raise e

            time.sleep(0.1)

def read_npz(path, max_retries=2):
    for attempt in range(max_retries):
        try:
            with np.load(path) as data:
                dep = data['arr_0'][0]
            return dep
        except Exception as e:
            print(f"Attempt {attempt + 1} failed for {path}: {str(e)}")

            restore_from_backup(path)

            try:
                with np.load(path) as data:
                    dep = data['arr_0'][0]
                return dep
            except Exception as e:
                # print(f"Still cannot load after restoration: {path}", flush=True)
                logging.error(f"Still cannot load after restoration: {path}")

                if attempt == max_retries - 1:
                    raise e

            time.sleep(0.1)

def read_calib(path):
    with open(path, 'r') as f:
        lines = f.readlines()

    intrinsic_line = None
    for line in lines:
        if line.startswith('t_camera_intrinsic:'):
            intrinsic_line = line.strip()
            break

    if not intrinsic_line:
        raise ValueError("t_camera_intrinsic not found in the file")

    values = list(map(float, intrinsic_line.split(':')[1].split()))
    intrinsic = np.array(values).reshape(3, 4)

    K_cam = intrinsic[:3, :3].astype(np.float32)

    return K_cam

def adjust_K_cam(K_cam, orig_size, resize_height, crop_size):
    H_orig, W_orig = orig_size
    H_crop, W_crop = crop_size

    scale_h = resize_height / H_orig
    scale_w = scale_h

    W_resized = int(W_orig * scale_w)

    offset_x = (W_resized - W_crop) // 2
    offset_y = (resize_height - H_crop) // 2

    K_cam = K_cam.copy()
    K_cam[0, 0] *= scale_w  # fx
    K_cam[0, 2] = K_cam[0, 2] * scale_w - offset_x # cx
    K_cam[1, 1] *= scale_h  # fy
    K_cam[1, 2] = K_cam[1, 2] * scale_h - offset_y # cy
    K_cam[0, 1] *= scale_w  # s

    return K_cam

class WaterScenes(BaseDataset):
    def __init__(self, args, mode, num_sample_test=70):
        super(WaterScenes, self).__init__(args, mode)

        self.args = args
        self.mode = mode
        self.num_sample_test = num_sample_test # 输入随机采样率
        assert self.num_sample_test in [30, 50, 70]

        self.use_raw_depth_as_input = self.args.use_raw_depth_as_input

        self.use_calib = False # only bpnet and dmd3c use

        self.use_rel_depth = False
        self.use_fit_depth = True

        self.use_fill = True # only lrru and r_comp use
        self.btm_gradient = True # lrru use False, r_comp use True

        if mode != 'train' and mode != 'val' and mode != 'test':
            raise NotImplementedError

        data_root = '{}/WaterScenes/'.format(sys_root)

        sample_list_path = os.path.join(data_root, mode+'.txt')
        # sample_list_path = os.path.join(data_root, 'split_mini/'+mode+'.txt') # 20%mini
        if os.path.exists(sample_list_path):
            with open(sample_list_path, 'r') as f:
                self.sample_list_rgb = f.readlines()
        else:
            raise FileExistsError

        # train输入5帧随机30~70雷达，gt是5帧分割雷达，test、val输入5帧随机30/50/70雷达
        self.sample_list_rgb = [os.path.join(data_root, i.strip()) for i in self.sample_list_rgb]
        self.sample_list_dep = [i.replace('/images/', '/radar_npz/VOCradar320_seg_5_frames_rand3070/').replace('.jpg', '.npz') for i in self.sample_list_rgb]

        self.sample_list_gt = [i.replace('/images/', '/radar_npz/VOCradar320_seg_5_frames/').replace('.jpg', '.npz') for i in self.sample_list_rgb]

        if self.use_calib:
            self.sample_list_calib = [i.replace('/images/', '/calib/').replace('.jpg', '.txt') for i in self.sample_list_rgb]

        if self.use_rel_depth:
            self.sample_list_rel = [i.replace('/images/', '/depth/depth_anything_v2_l_rel/').replace('.jpg', '.png') for i in self.sample_list_rgb]

        if self.use_fit_depth:
            self.sample_list_fit = [i.replace('/images/', '/depth/depth_anything_v2_l_fit/').replace('.jpg', '.png') for i in self.sample_list_rgb]

        if self.use_raw_depth_as_input:
            # self.sample_list_dep = [i.replace('/images/', '/radar_npz/VOCradar320_5_frames/').replace('.jpg', '.npz') for i in self.sample_list_rgb] # 未分割的5帧点云，不额外采样
            self.sample_list_dep = [i.replace('/images/', '/radar_npz/VOCradar320_seg_5_frames/').replace('.jpg', '.npz') for i in self.sample_list_rgb] # 使用深度和语义标签剔除5帧点云的无效点，不额外采样
        else:
            self.sample_list_dep = [i.replace('/images/', '/radar_npz/VOCradar320_seg_5_frames_rand'+str(int(self.num_sample_test))+'/').replace('.jpg', '.npz') for i in self.sample_list_rgb]

        if args.patch_height is None:
            args.patch_height = 180
            args.patch_width = 320

        self.height = args.patch_height
        self.width = args.patch_width

        if self.height == 180:
            self.crop_size = (180,320)
        elif self.height == 1080:
            self.crop_size = (1080,1920)
        else:
            raise print("Check the self.height !!")

    def __len__(self):
        return len(self.sample_list_rgb)

    def __getitem__(self, idx):
        rgb_path = self.sample_list_rgb[idx]
        dep_path = self.sample_list_dep[idx]
        gt_path = self.sample_list_gt[idx]

        # robust read
        rgb = read_img(rgb_path)
        dep = read_npz(dep_path)
        gt = read_npz(gt_path)

        orig_size = rgb.size
        if dep.shape == gt.shape == (320, 320):
            dep = dep[70:250, :] # 裁剪，180*320
            gt = gt[70:250, :]

        dep_np = np.array(dep).astype(np.float32)
        dep = Image.fromarray(dep_np.astype('float32'), mode='F')

        gt = np.array(gt).astype(np.float32)
        gt = Image.fromarray(gt.astype('float32'), mode='F')

        t_rgb = T.Compose([
            T.Resize(self.height),
            T.CenterCrop(self.crop_size),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        t_dep = T.Compose([
            T.Resize(self.height, T.transforms.InterpolationMode.NEAREST),
            T.CenterCrop(self.crop_size),
            self.ToNumpy(),
            T.ToTensor()
        ])

        rgb = t_rgb(rgb)
        dep = t_dep(dep)
        gt = t_dep(gt)

        fn, _ = os.path.splitext(os.path.basename(rgb_path))

        output = {'rgb': rgb, 'dep': dep, 'gt': gt, 'fn': fn}

        # ip_basic fill
        if self.use_fill:
            dep_ip = self.ipfill(dep_np, max_depth=self.args.max_depth, extrapolate=True, btm_gradient=self.btm_gradient, blur_type='gaussian').squeeze(0)
            dep_ip = Image.fromarray(dep_ip.astype('float32'), mode='F')

            dep_ip = t_dep(dep_ip)
            output['ip'] = dep_ip

        if self.use_calib:
            calib_path = self.sample_list_calib[idx]

            K_cam = read_calib(calib_path)

            K_cam = adjust_K_cam(
                K_cam,
                orig_size=orig_size,
                resize_height=self.height,
                crop_size=self.crop_size
            )

            output['k'] = K_cam

        if self.use_rel_depth:
            rel_path = self.sample_list_rel[idx]

            # robust read
            rel = read_depth(rel_path)

            rel = np.array(rel, dtype=np.float32)
            rel = Image.fromarray(rel, mode='F')

            t_rel = T.Compose([
                T.Resize(self.height),
                T.CenterCrop(self.crop_size),
                self.ToNumpy(),
                T.ToTensor()
            ])
            rel = t_rel(rel)

            output['rel'] = rel

        if self.use_fit_depth:
            fit_path = self.sample_list_fit[idx]

            # robust read
            fit = read_depth(fit_path)

            fit = np.array(fit, dtype=np.float32)
            fit = Image.fromarray(fit, mode='F')

            t_fit = T.Compose([
                T.Resize(self.height),
                T.CenterCrop(self.crop_size),
                self.ToNumpy(),
                T.ToTensor()
            ])
            fit = t_fit(fit)

            output['fit'] = fit

        return output
