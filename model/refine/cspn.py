import torch
import torch.nn as nn
import torch.nn.functional as F


class CSPNAccelerate(nn.Module):
    def __init__(self, kernel_size):
        super(CSPNAccelerate, self).__init__()
        self.kernel_size = kernel_size

    def forward(self, kernel, input, input0):
        bs = input.size()[0] # batch_size
        h, w = input.size()[2], input.size()[3]

        input_im2col = F.unfold(input, self.kernel_size, 1, self.kernel_size//2, 1)

        kernel = kernel.reshape(bs, self.kernel_size * self.kernel_size, h * w)

        input0 = input0.view(bs, 1, h * w)
        mid_index = int((self.kernel_size * self.kernel_size - 1) / 2)
        input_im2col[:, mid_index:mid_index + 1, :] = input0

        output = (input_im2col * kernel).sum(dim=1)
        return output.view(bs, 1, h, w) # [b,1,h,w]


class CSPN(nn.Module):
    def __init__(self, args, prop_kernel):
        super(CSPN, self).__init__()
        self.args = args
        self.prop_kernel = prop_kernel
        self.prop_time = self.args.prop_time

        self.cspn = CSPNAccelerate(self.prop_kernel)

    def forward(self, pred_init, guide, confidence=None, sparse_dep=None):
        guide_sum = torch.sum(guide.abs(), dim=1, keepdim=True)
        guide = torch.div(guide, guide_sum+1e-6)

        pred_inter = []
        depth = pred_init

        if self.args.preserve_input:
            sparse_mask = sparse_dep.sign()

        if self.args.conf_prop:
            assert confidence is not None
            sparse_dep = sparse_dep * confidence

        if self.args.data_name in ['NYU', 'IPAD', 'VOID', 'SUNRGBD']:
            for i in range(self.prop_time):
                depth = self.cspn(guide, depth, pred_init)
                if self.args.preserve_input:
                    depth = sparse_mask * sparse_dep + (1 - sparse_mask) * depth
                pred_inter.append(depth)

        elif self.args.data_name in ['KITTIDC', 'NUSCENE', 'WaterScenes']:
            for i in range(self.prop_time):
                if self.args.preserve_input:
                    depth = sparse_mask * sparse_dep + (1 - sparse_mask) * depth
                depth = self.cspn(guide, depth, pred_init)
                pred_inter.append(depth)

        return depth, pred_init, pred_inter, guide, confidence
