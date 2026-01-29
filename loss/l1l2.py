import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class L1L2Loss(nn.Module):
    def __init__(self, args):
        super(L1L2Loss, self).__init__()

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

    # L2损失
    def l2loss(self, pred, gt):
        mask = (gt > self.t_valid).type_as(pred).detach() # 二值监督掩码
        num_valid = torch.sum(mask, dim=[1, 2, 3]) # 有效值数量

        d2 = torch.sum(torch.pow(pred - gt, 2) * mask, dim=[1, 2, 3]) # L2损失

        return d2 / (num_valid + 1e-8)

# 最终监督，L1L2
class L1L2(L1L2Loss):
    def forward(self, output, sample, alpha=None):
        pred = output['pred'] # 深度图[b,1,h,w]
        gt = sample['gt'] # 真实深度，[b,1,h,w]

        # 深度图截断
        gt = torch.clamp(gt, min=0, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

        loss = self.l1l2comb(pred, gt) # L1L2组合监督

        return loss.mean()

# 渐进监督，a^i*(L1L2)
class DeepL1L2(L1L2Loss):
    def forward(self, output, sample, alpha=0.8):
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n
        gt = sample['gt'] # 真实深度，[b,1,h,w]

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
            loss = loss + w * self.l1l2comb(pred, gt) # L1L2组合损失
        loss = loss / weight

        return loss.mean()

# 渐进监督，a^i*(L1L2)
class DeepL1L22(L1L2Loss):
    def forward(self, output, sample, alpha=0.8):
        mono_inter = output['mono_inter'] # 深度图，[b,1,h,w]*n
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n
        gt = sample['gt'] # 真实深度，[b,1,h,w]

        gt = torch.clamp(gt, min=0, max=self.max_depth) # 深度图截断

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, (mono, pred) in enumerate(zip(mono_inter, pred_inter)):
            if pred.shape != gt.shape:
                mono = F.interpolate(mono, gt.shape[-2:], mode='bilinear', align_corners=True)
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            mono = torch.clamp(mono, min=self.min_depth, max=self.max_depth) # 深度图截断
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth) # 深度图截断

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.l1l2comb(mono, gt) + w * self.l1l2comb(pred, gt) # L1L2组合损失
        loss = loss / (weight * 2)

        return loss.mean()

# 渐进监督，a^i*(L2)
class DeepL2(L1L2Loss):
    def forward(self, output, sample, alpha=0.8):
        pred_inter = output['pred_inter'] # 深度图，[b,1,h,w]*n
        gt = sample['gt'] # 真实深度，[b,1,h,w]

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
            loss = loss + w * self.l2loss(pred, gt) # L2损失
        loss = loss / weight

        return loss.mean()
