import torch
import torch.nn as nn
import torch.nn.functional as F

# 空间金字塔池化，用于稀疏预处理
class SpatialPyramidPooling(nn.Module):
    def __init__(self, pool_type='max_pool', pool_sizes=[1, 2, 3, 4]):
        super(SpatialPyramidPooling, self).__init__()
        self.pool_type = pool_type
        self.pool_sizes = pool_sizes

    def forward(self, x):
        _, _, h, w = x.size()

        pool_outputs = []

        for pool_size in self.pool_sizes:
            pool_h = h // pool_size
            pool_w = w // pool_size

            if self.pool_type == 'max_pool':
                pool = F.adaptive_max_pool2d
            elif self.pool_type == 'avg_pool':
                pool = F.adaptive_avg_pool2d
            else:
                raise ValueError("Invalid pool type. Please choose 'max_pool' or 'avg_pool'.")

            pooled = pool(x, (pool_h, pool_w))
            pooled = F.interpolate(pooled, size=(h, w), mode='nearest')

            pool_outputs.append(pooled)

        spp_output = torch.cat(pool_outputs, dim=1)

        return spp_output
