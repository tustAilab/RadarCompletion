import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from loss.midas_loss import ScaleAndShiftInvariantLoss, GradientMatchingLoss

class L1L2_SSIGM(nn.Module):
    def __init__(self, args):
        super(L1L2_SSIGM, self).__init__()
        self.args = args
        self.max_depth = args.max_depth
        self.min_depth = args.min_depth
        self.t_valid = self.min_depth

    # L1L2组合损失
    def l1l2comb(self, pred, gt):
        mask = (gt > self.t_valid).type_as(pred).detach() # 二值监督掩码
        num_valid = torch.sum(mask, dim=[1, 2, 3]) # 有效值数量

        d1 = torch.sum(torch.abs(pred - gt) * mask, dim=[1, 2, 3]) # L1损失
        d2 = torch.sum(torch.pow(pred - gt, 2) * mask, dim=[1, 2, 3]) # L2损失

        return (d1+d2) * 0.1 / (num_valid + 1e-8)

    # 尺度平移不变(仿射不变)损失+梯度匹配损失
    def ssigm(self, pred, gt):
        pred, gt = pred.squeeze(1), gt.squeeze(1)
        assert len(pred.shape) == len(gt.shape) == 3, [pred.shape, gt.shape]

        if self.max_depth is not None: # 布尔掩码
            mask = torch.logical_and(gt > self.min_depth, gt <= self.max_depth)
        else:
            mask = gt > self.min_depth

        # https://gist.github.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0
        ssi_gm_loss = ScaleAndShiftInvariantLoss(self.args)

        return ssi_gm_loss(pred, gt, mask) / 10.0

    # 尺度平移不变(仿射不变)损失+梯度匹配损失
    def static_ssigm(self, pred, gt):
        pred, gt = pred.squeeze(1), gt.squeeze(1)
        assert len(pred.shape) == len(gt.shape) == 3, [pred.shape, gt.shape]

        if self.max_depth is not None: # 布尔掩码
            mask = torch.logical_and(gt > self.min_depth, gt <= self.max_depth)
        else:
            mask = gt > self.min_depth

        # https://gist.github.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0
        ssi_gm_loss = ScaleAndShiftInvariantLoss(self.args, static=True)

        return ssi_gm_loss(pred, gt, mask) / 10.0

    # 梯度匹配损失
    def gm(self, pred, gt):
        pred, gt = pred.squeeze(1), gt.squeeze(1)
        assert len(pred.shape) == len(gt.shape) == 3, [pred.shape, gt.shape]

        if self.max_depth is not None: # 布尔掩码
            mask = torch.logical_and(gt > self.min_depth, gt <= self.max_depth)
        else:
            mask = gt > self.min_depth

        # https://gist.github.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0
        gm_loss = GradientMatchingLoss()

        return gm_loss(pred, gt, mask) / 10.0

    # 组合损失
    def comb_loss(self, pred, gt, gtr, beta=0.9):
        l1l2_loss = self.l1l2comb(pred, gt) # 稀疏点监督
        ssigm_loss = self.ssigm(pred, gtr) # 相对深度监督

        return beta * l1l2_loss + (1 - beta) * ssigm_loss # 组合损失

    # 静止组合损失
    def static_comb_loss(self, pred, gt, gtr, beta=0.9):
        l1l2_loss = self.l1l2comb(pred, gt) # 稀疏点监督
        ssigm_loss = self.static_ssigm(pred, gtr) # 相对深度监督

        return beta * l1l2_loss + (1 - beta) * ssigm_loss # 组合损失

    # 组合梯度匹配损失
    def comb_gm_loss(self, pred, gt, gtr, beta=0.9):
        l1l2_loss = self.l1l2comb(pred, gt) # 稀疏点监督
        gm_loss = self.gm(pred, gtr) # 相对深度监督

        return beta * l1l2_loss + (1 - beta) * gm_loss # 组合损失

    # 深度比率损失
    def rateloss(self, pred, gt, gtr):
        mask = (gt > self.t_valid).type_as(pred).detach() # 二值监督掩码

        pred_mean = pred.mean(dim=[1, 2, 3], keepdim=True) # 深度均值
        gtr_mean = gtr.mean(dim=[1, 2, 3], keepdim=True)

        pred_ratio = pred / (pred_mean + 1e-6) * mask # 深度比率
        gtr_ratio = gtr / (gtr_mean + 1e-6) * mask

        return self.l1l2comb(pred_ratio, gtr_ratio) * 100.0 # L1L2组合损失

# 最终监督，L1L2+SSIGM
class LSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=None, beta=0.9):
        pred = output['pred'] # 深度图，[b,1,h,w]

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        # 深度图截断
        gt = torch.clamp(gt, min=0, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

        loss = self.comb_loss(pred, gt, fit, beta=beta) # 传播损失

        return loss.mean()

# 最终监督，L1L2+SSIGM
class StaticLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=None, beta=0.9):
        pred = output['pred'] # 深度图，[b,1,h,w]

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        # 深度图截断
        gt = torch.clamp(gt, min=0, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

        loss = self.static_comb_loss(pred, gt, fit, beta=beta) # 传播损失

        return loss.mean()

# 渐进监督，a^i*(L1L2+SSIGM)
class DeepLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        gt = torch.clamp(gt, min=0, max=self.max_depth) # 深度图截断

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth) # 深度图截断

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta) # 传播损失
        loss = loss / weight

        return loss.mean()

# 渐进监督，a^i*(L1L2+SSIGM)
class DeepStaticLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        gt = torch.clamp(gt, min=0, max=self.max_depth) # 深度图截断

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth) # 深度图截断

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.static_comb_loss(pred, gt, fit, beta=beta) # 传播损失
        loss = loss / weight

        return loss.mean()

# # 渐进监督，RA+a^i*(L1L2+SSIGM)
# class DeepLSG(L1L2_SSIGM):
#     def forward(self, output, sample, alpha=0.8, beta=0.9):
#         pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n

#         gt = sample['gt'] # 真实深度，[b,1,h,w]
#         fit = sample['fit'] # 拟合深度，[b,1,h,w]

#         gt = torch.clamp(gt, min=0, max=self.max_depth) # 深度图截断

#         loss = 0
#         weight = 0
#         N = len(pred_inter)
#         for i, pred in enumerate(pred_inter):
#             pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth) # 深度图截断

#             w = math.pow(alpha, N - i - 1)
#             weight = weight + w
#             loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta) # 传播损失
#         loss = loss / weight

#         loss = loss + self.rateloss(pred, gt, fit) # 深度比率损失

#         return loss.mean()

# 渐进监督，L1L2+(L1L2+SSIGM)
class L1L2_LSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=None, beta=0.9):
        pred = output['pred'] # 深度图，[b,1,h,w]
        init = output['pred_init'] # 初始深度，[b,1,h,w]

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        # 深度图截断
        gt = torch.clamp(gt, min=0, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)
        init = torch.clamp(init, min=self.min_depth, max=self.max_depth)

        loss = self.comb_loss(pred, gt, fit, beta=beta) # 传播损失

        lamb = 0.1
        loss = lamb * self.l1l2comb(init, fit) + (1 - lamb) * loss # 组合损失

        return loss.mean()

# 渐进监督，L1L2+a^i*(L1L2+SSIGM)
class L1L2_DeepLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        init = output['pred_init'] # 初始深度，[b,1,h,w]
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        # 深度图截断
        gt = torch.clamp(gt, min=0, max=self.max_depth)
        init = torch.clamp(init, min=self.min_depth, max=self.max_depth)

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth) # 深度图截断

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta) # 传播损失
        loss = loss / weight

        lamb = 0.1
        loss = lamb * self.l1l2comb(init, fit) + (1 - lamb) * loss # 组合损失

        return loss.mean()

# 渐进监督，LSG+a^i*(L1L2+SSIGM)
class LSG_DeepLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        # 深度图截断
        gt = torch.clamp(gt, min=0, max=self.max_depth)

        loss = 0
        weight = 0
        N = len(pred_inter) - 1
        for i, pred in enumerate(pred_inter[:-1]):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth) # 深度图截断

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta) # 传播损失
        loss = loss / weight

        lamb = 0.1
        loss = lamb * self.comb_loss(pred_inter[-1], gt, fit, beta=beta) + (1 - lamb) * loss # 组合损失

        return loss.mean()

# 渐进监督，a^i*(L1L2+GM)
class DeepGM(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n

        gt = sample['gt'] # 真实深度，[b,1,h,w]
        fit = sample['fit'] # 拟合深度，[b,1,h,w]

        gt = torch.clamp(gt, min=0, max=self.max_depth) # 深度图截断

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth) # 深度图截断

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_gm_loss(pred, gt, fit, beta=beta) # 传播损失
        loss = loss / weight

        return loss.mean()
