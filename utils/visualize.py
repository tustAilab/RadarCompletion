import torch
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image
import os
import cv2
import warnings
warnings.filterwarnings('ignore')

def dilation(image):
    kernel = np.ones((3, 3), np.uint8) * 1
    return cv2.dilate(image, kernel, iterations=2)

class visualize():
    def __init__(self, args, color_mode='jet'):
        self.cm = cm.get_cmap(color_mode)
        self.dilation_size = args.dilation_size
        self.max_depth = args.max_depth
        self.args = args

        self.img_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        self.img_std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)

    def data_put(self, sample, output):
        self.rgb = sample['rgb']
        self.dep = sample['dep'].detach()
        try:
            self.gt = sample['gt'].detach()
        except:
            self.rel = self.dep
        try:
            self.rel = sample['rel'].detach()
        except:
            self.rel = self.dep
        try:
            self.fit = sample['fit'].detach()
        except:
            self.fit = self.dep

        self.pred = output['pred'].detach()
        try:
            self.initial_pred = output['pred_init'].detach()
        except:
            self.initial_pred = output['pred'].detach()
        try:
            self.guidance = output['guidance'].detach()
        except:
            self.guidance = output['pred'].detach()
        try:
            self.confidence = output['confidence'].detach()
        except:
            self.confidence = output['pred'].detach()
        try:
            self.pred_inter = [pred_inter.detach() for pred_inter in output['pred_inter']]
        except:
            self.pred_inter = [output['pred'].detach()]

    def depth(self, type, idx, path_to_save, save_grey=False):
        if not os.path.exists(path_to_save):
            os.makedirs(path_to_save)

        if type == 'sparse':
            x = self.dep
        elif type == 'gt':
            x = self.gt
        elif type == 'rel':
            x = self.rel
        elif type == 'fit':
            x = self.fit
        elif type == 'pred':
            x = self.pred
        elif type == 'initial':
            x = self.initial_pred
        elif type == 'inter':
            x = self.pred_inter
        elif type == 'all':
            pass
        else:
            raise Exception('Choose from sparse, pred, gt and all')

        if x == None:
            return

        if not isinstance(x, list): xs = [x]
        else: xs = x

        for i, x in enumerate(xs):
            # # 输入点云覆盖
            # if not type in ['sparse', 'gt', 'inter']:
            #     assert self.dep is not None
            #     mask = self.dep != 0
            #     x[mask] = self.dep[mask]

            x = x.data.cpu()
            if self.args.data_name == "IPAD":
                x = x[0][0].numpy() / x.max().item()

            x_2 = x[0][0].numpy()

            # # @@保存实际距离的npz点云数据
            # if type == 'pred':
            #     path_save_npz = '{}/npz/{}.npz'.format(path_to_save, idx)
            #     os.makedirs(os.path.dirname(path_save_npz), exist_ok=True)
            #     np.savez_compressed(path_save_npz, x_2)

            if self.args.data_name == 'USVInland':
                x_2 = x_2 / 50. * 255. # 用于保存USVInland的拟合和稀疏匹配结果

            if save_grey:
                x_2 = Image.fromarray(x_2.astype(np.uint8)) # 用于保存灰度图
            else: # 类似depth_anything_v2的伪彩色图像
                if self.args.data_name == 'USVInland':
                    self.cm = cm.get_cmap('plasma')
                    x_2 = np.clip(x_2 * 5.0, 0, 255) # 缩放+截断
                else:
                    self.cm = cm.get_cmap('Spectral_r')
                    x_2 = (x_2 - x_2.min()) / (x_2.max() - x_2.min()) * 255.0 ## 缩放

                x_2 = x_2.astype(np.uint8)
                x_2 = (self.cm(x_2)[:, :, :3] * 255).astype(np.uint8)

                # if type == 'sparse' or type == 'gt':
                #     x_2 = dilation(x_2)
                x_2 = Image.fromarray(x_2[:, :, :3], 'RGB')

            if type == 'inter':
                path_save = '{}/{}_{}_{}.png'.format(path_to_save, idx, type, i)
            else:
                path_save = '{}/{}_{}.png'.format(path_to_save, idx, type)
                # path_save = '{}/{}.png'.format(path_to_save, idx) # 无类型后缀

            os.makedirs(os.path.dirname(path_save), exist_ok=True)
            x_2.save(path_save)

    def depth_pred(self, type, idx, path_to_save):
        if not os.path.exists(path_to_save):
            os.makedirs(path_to_save)

        if type == 'pred':
            x = self.pred
        else:
            raise Exception('Choose pred')

        if x == None:
            return

        x = x.data.cpu()
        if self.args.data_name == "KITTIDC":
            x_2 = x[0][0].numpy() * 256.0

        x_2 = x_2.astype(np.uint16)
        x_2 = Image.fromarray(x_2)

        path_save = '{}/{}.png'.format(path_to_save, idx)
        os.makedirs(os.path.dirname(path_save), exist_ok=True)
        x_2.save(path_save)

    def depth_iteration(self, idx, path_to_save):
        depth_list = self.depth_list
        if depth_list == None:
            return
        if not os.path.exists(path_to_save):
            os.makedirs(path_to_save)
        for i, x in enumerate(depth_list):
            x = x.data.cpu()
            x = x[0][0].numpy() / self.max_depth
            x = (255.0 * self.cm(x)).astype('uint8')
            x = Image.fromarray(x[:, :, :3], 'RGB')

            path_save = '{}/{}_{}.png'.format(path_to_save, idx, i)
            x.save(path_save)

    def error_map(self, type, idx, path_to_save):
        if not os.path.exists(path_to_save):
            os.makedirs(path_to_save)

        gt = self.gt
        gt = gt.data.cpu()
        gt = gt[0][0]

        pred = self.pred
        pred = pred.data.cpu()
        pred = pred[0][0]

        if type == 'l1':
            error = (gt - pred).abs()
        elif type == 'l2':
            error = (gt - pred) ** 2
        else:
            Exception('Choose from l1, l2')

        error = error.numpy()
        plt.figure(figsize=(8, 6))
        plt.imshow(error)
        plt.colorbar()
        plt.show()
        plt.savefig('{}/{}_{}.png'.format(path_to_save, idx, type))

    def RGB(self, idx, path_to_save):

        if not os.path.exists(path_to_save):
            os.makedirs(path_to_save)

        x = self.rgb
        x.mul_(self.img_std.type_as(x)).add_(self.img_mean.type_as(x))
        x = x.data.cpu()
        x = np.transpose(x[0].numpy(), (1, 2, 0))
        x = (255.0 * x)
        x = np.clip(x, 0, 256).astype('uint8')
        x = Image.fromarray(x, 'RGB')
        path_save = '{}/{}_rgb.png'.format(path_to_save, idx)
        x.save(path_save)

    def save_all_nyu_gt_sparse_rgb_errormap(self, idx, path_to_save):
        self.path_output = path_to_save
        os.makedirs(self.path_output, exist_ok=True)

        print('start to save image-idx[%d]' % (idx))

        pred = torch.clamp(self.pred, min=0)
        rgb = self.rgb
        dep = self.dep
        gt = self.gt

        rgb.mul_(self.img_std.type_as(rgb)).add_(self.img_mean.type_as(rgb))

        rgb = rgb[0, :, :, :].data.cpu().numpy()
        dep = dep[0, 0, :, :].data.cpu().numpy()
        pred = pred[0, 0, :, :].data.cpu().numpy()
        gt = gt[0, 0, :, :].data.cpu().numpy()

        dep_mask = np.where([dep>0])
        dep_value = dep[np.where(dep>0)]
        dep_x, dep_y = dep_mask[1], dep_mask[2]

        rgb = 255.0 * np.transpose(rgb, (1, 2, 0))
        dep = dep / self.args.max_depth
        pred = pred / self.args.max_depth
        gt = gt / self.args.max_depth

        mindepth = min(gt.min(), pred.min())
        maxdepth = max(gt.max(), pred.max())

        dpi_ = 500
        num_col = 3
        num_row = 2
        idx_fig = 0
        plt.figure(figsize=(num_col * 8, num_row * 6))

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(np.uint8(rgb), aspect='auto')
        plt.scatter(dep_y, dep_x, c=dep_value, s=20, cmap=self.cm,marker='s')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('rgb')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(dilation(dep), aspect='auto', cmap=self.cm, interpolation='nearest')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('input sparser depth')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(pred, aspect='auto', vmin=mindepth, vmax=maxdepth, cmap=self.cm, interpolation='nearest')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('pred depth')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(dilation(gt), aspect='auto', vmin=mindepth, vmax=maxdepth, cmap=self.cm, interpolation='nearest')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('gt depth')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        err = np.abs(gt - pred)
        plt.imshow(err, aspect='auto', cmap='jet', interpolation='nearest', vmin=0, vmax=0.01)
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('error map_1')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        err = np.abs(gt - pred)
        plt.imshow(err, aspect='auto', cmap='jet', interpolation='nearest', vmin=0, vmax=0.20)
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('error map_4')

        plt.savefig(os.path.join(self.path_output, '{:04d}.svg'.format(idx)))
        plt.close('all')


    def save_all_kitti_gt_sparse_rgb_errormap(self, idx, path_to_save):
        self.path_output = path_to_save
        os.makedirs(self.path_output, exist_ok=True)

        print('start to save image-idx[%d]' % (idx))

        pred = torch.clamp(self.pred, min=0)
        init_depth = torch.clamp(self.initial_pred, min=0)
        rgb = self.rgb
        dep = self.dep
        gt = self.gt

        rgb.mul_(self.img_std.type_as(rgb)).add_(self.img_mean.type_as(rgb))

        rgb = rgb[0, :, :, :].data.cpu().numpy()
        dep = dep[0, 0, :, :].data.cpu().numpy()
        pred = pred[0, 0, :, :].data.cpu().numpy()
        init_depth = init_depth[0, 0, :, :].data.cpu().numpy()
        gt = gt[0, 0, :, :].data.cpu().numpy()

        rgb = 255.0 * np.transpose(rgb, (1, 2, 0))
        dep = dep / self.args.max_depth
        pred = pred / self.args.max_depth
        init_depth = init_depth / self.args.max_depth
        gt = gt / self.args.max_depth

        mindepth = max(gt.min(), pred.min())
        maxdepth = max(gt.max(), pred.max())

        dpi_ = 500
        num_col = 1
        num_row = 5
        idx_fig = 0
        plt.figure(figsize=(num_col * 36, num_row * 6))

        colormap = cm.get_cmap(self.args.color_mode, 256)
        newcmp = ListedColormap(colormap(np.linspace(0.09, 1, 256)))
        self.cm = newcmp

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(np.uint8(rgb), aspect='auto')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('rgb')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(dilation(dep), aspect='auto', vmin=mindepth, vmax=maxdepth, cmap=self.cm, interpolation='nearest')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('input sparser depth')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(pred, aspect='auto', vmin=mindepth, vmax=maxdepth, cmap=self.cm, interpolation='nearest')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('pred depth')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        plt.imshow(dilation(gt), aspect='auto', vmin=mindepth, vmax=maxdepth, cmap=self.cm, interpolation='nearest')
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('gt depth')

        idx_fig = idx_fig + 1
        plt.subplot(num_row, num_col, idx_fig)
        err = np.abs(gt - pred)
        plt.imshow(err, aspect='auto', cmap='jet', interpolation='nearest', vmin=0, vmax=0.01)
        plt.axis('off')
        plt.tight_layout()
        plt.colorbar()
        plt.title('error map_1')

        plt.savefig(os.path.join(self.path_output, '{:04d}.svg'.format(idx)))
        plt.close('all')
