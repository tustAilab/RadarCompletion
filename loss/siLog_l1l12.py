import torch
import torch.nn as nn

class Loss(nn.Module):
    def __init__(self, args):
        super(Loss, self).__init__()

        self.max_depth = args.max_depth
        self.min_depth = args.min_depth

    def forward(self, output, sample):
        pred = output['pred'] # 深度图[b,1,h,w]
        init = output['pred_init'] # 相对深度[b,1,h,w]

        gt = sample['gt'] # 真实深度，[b,1,h,w]

        # 按照深度截断
        gt = torch.clamp(gt, min=self.min_depth, max=self.max_depth)
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)
        init = torch.clamp(init, min=self.min_depth, max=self.max_depth)

        mask = (gt > self.min_depth).type_as(pred).detach() # 二值监督掩码

        if self.max_depth is not None: # 布尔掩码
            valid_mask = torch.logical_and(gt > self.min_depth, gt <= self.max_depth)
        else:
            valid_mask = gt > self.min_depth

        g = torch.log(init[valid_mask]) - torch.log(gt[valid_mask]) # 𝛿delta=log(相对)-log(gt)
        Dg = torch.var(g) + 0.15 * torch.pow(torch.mean(g), 2) # 尺度不变损失，系数和方差项与论文不同

        d1 = torch.sum(torch.pow(pred - gt, 2) * mask, dim=[1, 2, 3]) # L2损失
        d2 = torch.sum(torch.abs(pred - gt) * mask, dim=[1, 2, 3]) # L1损失
        d3 = torch.sqrt(Dg)

        num_valid = torch.sum(mask, dim=[1, 2, 3]) # 有效值数量
        loss = (d1+d2) * 0.1 / (num_valid + 1e-8) + d3 # 最终损失=0.1*组合损失+尺度不变损失，系数与论文不同

        return loss.mean()
