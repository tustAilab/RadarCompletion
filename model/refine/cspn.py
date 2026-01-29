import torch
import torch.nn as nn
import torch.nn.functional as F


class CSPNAccelerate(nn.Module):
    def __init__(self, kernel_size):
        super(CSPNAccelerate, self).__init__()
        self.kernel_size = kernel_size

    def forward(self, kernel, input, input0): # 引导图[b,9*9,h,w]，深度图[b,1,h,w]，初始深度[b,1,h,w]
        bs = input.size()[0] # batch_size
        h, w = input.size()[2], input.size()[3]

        input_im2col = F.unfold(input, self.kernel_size, 1, self.kernel_size//2, 1) # (1): 9*9窗口展开，[b,9*9,h*w]

        kernel = kernel.reshape(bs, self.kernel_size * self.kernel_size, h * w) # 引导图，[b,9*9,h*w]

        input0 = input0.view(bs, 1, h * w) # 初始深度，[b,1,h*w]
        mid_index = int((self.kernel_size * self.kernel_size - 1) / 2) # 通道中心位置索引，对应展开的中心点
        input_im2col[:, mid_index:mid_index + 1, :] = input0 # (2): 展开图通道中心赋为初始深度，[b,9*9,h*w]

        output = (input_im2col * kernel).sum(dim=1) # (3): 卷积，sum(展开图*引导权重)，[b,1,h*w]
        return output.view(bs, 1, h, w) # [b,1,h,w]


class CSPN(nn.Module):
    def __init__(self, args, prop_kernel):
        super(CSPN, self).__init__()
        self.args = args
        self.prop_kernel = prop_kernel
        self.prop_time = self.args.prop_time

        self.cspn = CSPNAccelerate(self.prop_kernel)

    def forward(self, pred_init, guide, confidence=None, sparse_dep=None):
        guide_sum = torch.sum(guide.abs(), dim=1, keepdim=True) # 引导图沿通道求和，[b,k^2,h,w]->[b,1,h,w]
        guide = torch.div(guide, guide_sum+1e-6) # 逐元素除法，在通道上归一化引导图，[b,k^2,h,w]

        pred_inter = [] # 空间传播结果列表
        depth = pred_init # 深度图=初始深度，[b,1,h,w]

        if self.args.preserve_input:
            sparse_mask = sparse_dep.sign() # 稀疏掩码，正1负-1零0

        if self.args.conf_prop:
            assert confidence is not None
            sparse_dep = sparse_dep * confidence # 稀疏深度*=置信图，[b,1,h,w]

        if self.args.data_name in ['NYU', 'IPAD', 'VOID', 'SUNRGBD']:
            for i in range(self.prop_time):
                depth = self.cspn(guide, depth, pred_init)
                if self.args.preserve_input:
                    depth = sparse_mask * sparse_dep + (1 - sparse_mask) * depth
                pred_inter.append(depth)

        elif self.args.data_name in ['KITTIDC', 'NUSCENE', 'WaterScenes']:
            for i in range(self.prop_time): # 传播次数
                if self.args.preserve_input:
                    depth = sparse_mask * sparse_dep + (1 - sparse_mask) * depth # 直接映射稀疏深度
                depth = self.cspn(guide, depth, pred_init) # 卷积空间传播
                pred_inter.append(depth) # 本次空间传播结果

        return depth, pred_init, pred_inter, guide, confidence
