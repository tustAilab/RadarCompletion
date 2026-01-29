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


    def l1l2comb(self, pred, gt):
        mask = (gt > self.t_valid).type_as(pred).detach()
        num_valid = torch.sum(mask, dim=[1, 2, 3])

        d1 = torch.sum(torch.abs(pred - gt) * mask, dim=[1, 2, 3])
        d2 = torch.sum(torch.pow(pred - gt, 2) * mask, dim=[1, 2, 3])

        return (d1+d2) * 0.1 / (num_valid + 1e-8)


    def ssigm(self, pred, gt):
        pred, gt = pred.squeeze(1), gt.squeeze(1)
        assert len(pred.shape) == len(gt.shape) == 3, [pred.shape, gt.shape]

        if self.max_depth is not None:
            mask = torch.logical_and(gt > self.min_depth, gt <= self.max_depth)
        else:
            mask = gt > self.min_depth

        # https://gist.github.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0
        ssi_gm_loss = ScaleAndShiftInvariantLoss(self.args)

        return ssi_gm_loss(pred, gt, mask) / 10.0


    def static_ssigm(self, pred, gt):
        pred, gt = pred.squeeze(1), gt.squeeze(1)
        assert len(pred.shape) == len(gt.shape) == 3, [pred.shape, gt.shape]

        if self.max_depth is not None:
            mask = torch.logical_and(gt > self.min_depth, gt <= self.max_depth)
        else:
            mask = gt > self.min_depth

        # https://gist.github.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0
        ssi_gm_loss = ScaleAndShiftInvariantLoss(self.args, static=True)

        return ssi_gm_loss(pred, gt, mask) / 10.0


    def gm(self, pred, gt):
        pred, gt = pred.squeeze(1), gt.squeeze(1)
        assert len(pred.shape) == len(gt.shape) == 3, [pred.shape, gt.shape]

        if self.max_depth is not None:
            mask = torch.logical_and(gt > self.min_depth, gt <= self.max_depth)
        else:
            mask = gt > self.min_depth

        # https://gist.github.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0
        gm_loss = GradientMatchingLoss()

        return gm_loss(pred, gt, mask) / 10.0


    def comb_loss(self, pred, gt, gtr, beta=0.9):
        l1l2_loss = self.l1l2comb(pred, gt)
        ssigm_loss = self.ssigm(pred, gtr)

        return beta * l1l2_loss + (1 - beta) * ssigm_loss


    def static_comb_loss(self, pred, gt, gtr, beta=0.9):
        l1l2_loss = self.l1l2comb(pred, gt)
        ssigm_loss = self.static_ssigm(pred, gtr)

        return beta * l1l2_loss + (1 - beta) * ssigm_loss


    def comb_gm_loss(self, pred, gt, gtr, beta=0.9):
        l1l2_loss = self.l1l2comb(pred, gt)
        gm_loss = self.gm(pred, gtr)

        return beta * l1l2_loss + (1 - beta) * gm_loss


    def rateloss(self, pred, gt, gtr):
        mask = (gt > self.t_valid).type_as(pred).detach()

        pred_mean = pred.mean(dim=[1, 2, 3], keepdim=True)
        gtr_mean = gtr.mean(dim=[1, 2, 3], keepdim=True)

        pred_ratio = pred / (pred_mean + 1e-6) * mask
        gtr_ratio = gtr / (gtr_mean + 1e-6) * mask

        return self.l1l2comb(pred_ratio, gtr_ratio) * 100.0


class LSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=None, beta=0.9):
        pred = output['pred']

        gt = sample['gt']
        fit = sample['fit']


        gt = torch.clamp(gt, min=0, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

        loss = self.comb_loss(pred, gt, fit, beta=beta)

        return loss.mean()


class StaticLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=None, beta=0.9):
        pred = output['pred']

        gt = sample['gt']
        fit = sample['fit']


        gt = torch.clamp(gt, min=0, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

        loss = self.static_comb_loss(pred, gt, fit, beta=beta)

        return loss.mean()


class DeepLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter']

        gt = sample['gt']
        fit = sample['fit']

        gt = torch.clamp(gt, min=0, max=self.max_depth)

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta)
        loss = loss / weight

        return loss.mean()


class DeepStaticLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter']

        gt = sample['gt']
        fit = sample['fit']

        gt = torch.clamp(gt, min=0, max=self.max_depth)

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.static_comb_loss(pred, gt, fit, beta=beta)
        loss = loss / weight

        return loss.mean()

#
# class DeepLSG(L1L2_SSIGM):
#     def forward(self, output, sample, alpha=0.8, beta=0.9):
#         pred_inter = output['pred_inter']

#         gt = sample['gt']
#         fit = sample['fit']

#         gt = torch.clamp(gt, min=0, max=self.max_depth)

#         loss = 0
#         weight = 0
#         N = len(pred_inter)
#         for i, pred in enumerate(pred_inter):
#             pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

#             w = math.pow(alpha, N - i - 1)
#             weight = weight + w
#             loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta)
#         loss = loss / weight

#         loss = loss + self.rateloss(pred, gt, fit)

#         return loss.mean()


class L1L2_LSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=None, beta=0.9):
        pred = output['pred']
        init = output['pred_init']

        gt = sample['gt']
        fit = sample['fit']


        gt = torch.clamp(gt, min=0, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)
        init = torch.clamp(init, min=self.min_depth, max=self.max_depth)

        loss = self.comb_loss(pred, gt, fit, beta=beta)

        lamb = 0.1
        loss = lamb * self.l1l2comb(init, fit) + (1 - lamb) * loss

        return loss.mean()


class L1L2_DeepLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        init = output['pred_init']
        pred_inter = output['pred_inter']

        gt = sample['gt']
        fit = sample['fit']


        gt = torch.clamp(gt, min=0, max=self.max_depth)
        init = torch.clamp(init, min=self.min_depth, max=self.max_depth)

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta)
        loss = loss / weight

        lamb = 0.1
        loss = lamb * self.l1l2comb(init, fit) + (1 - lamb) * loss

        return loss.mean()


class LSG_DeepLSG(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter']

        gt = sample['gt']
        fit = sample['fit']


        gt = torch.clamp(gt, min=0, max=self.max_depth)

        loss = 0
        weight = 0
        N = len(pred_inter) - 1
        for i, pred in enumerate(pred_inter[:-1]):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_loss(pred, gt, fit, beta=beta)
        loss = loss / weight

        lamb = 0.1
        loss = lamb * self.comb_loss(pred_inter[-1], gt, fit, beta=beta) + (1 - lamb) * loss

        return loss.mean()


class DeepGM(L1L2_SSIGM):
    def forward(self, output, sample, alpha=0.8, beta=0.9):
        pred_inter = output['pred_inter']

        gt = sample['gt']
        fit = sample['fit']

        gt = torch.clamp(gt, min=0, max=self.max_depth)

        loss = 0
        weight = 0
        N = len(pred_inter)
        for i, pred in enumerate(pred_inter):
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
            pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)

            w = math.pow(alpha, N - i - 1)
            weight = weight + w
            loss = loss + w * self.comb_gm_loss(pred, gt, fit, beta=beta)
        loss = loss / weight

        return loss.mean()
