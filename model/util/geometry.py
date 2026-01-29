import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, bias=False,
                 norm_layer=None, act_layer=None, **kwargs):
        super(BasicConv2d, self).__init__()
        layers = [nn.Conv2d(in_channels, out_channels,
                            kernel_size=kernel_size, stride=stride, padding=padding, bias=bias, **kwargs)]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))
        if act_layer is not None:
            layers.append(act_layer())

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        x = self.block(x)
        return x


class BasicDeconv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False,
                 norm_layer=None, act_layer=None, **kwargs):
        super(BasicDeconv2d, self).__init__()
        layers = [nn.ConvTranspose2d(in_channels, out_channels,
                                     kernel_size=kernel_size, stride=stride, padding=padding, bias=bias, **kwargs)]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))
        if act_layer is not None:
            layers.append(act_layer())

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        x = self.block(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_planes, planes, norm_fn='group', stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

        num_groups = planes // 8

        if norm_fn == 'group':
            self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)
            self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)

        elif norm_fn == 'batch':
            self.norm1 = nn.BatchNorm2d(planes)
            self.norm2 = nn.BatchNorm2d(planes)
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.BatchNorm2d(planes)

        elif norm_fn == 'instance':
            self.norm1 = nn.InstanceNorm2d(planes)
            self.norm2 = nn.InstanceNorm2d(planes)
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.InstanceNorm2d(planes)

        elif norm_fn == 'none':
            self.norm1 = nn.Sequential()
            self.norm2 = nn.Sequential()
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.Sequential()

        if stride == 1 and in_planes == planes:
            self.downsample = None

        else:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride), self.norm3)

    def forward(self, x):
        y = x
        y = self.conv1(y)
        y = self.norm1(y)
        y = self.relu(y)
        y = self.conv2(y)
        y = self.norm2(y)
        y = self.relu(y)

        if self.downsample is not None:
            x = self.downsample(x)

        return self.relu(x+y)

# 局部二进制滤波
class LBPEncoder(nn.Module):
    """
    Computes the modified Local Binary Patterns (LBP) of an image using custom neighbor offsets.
    https://github.com/YaoChengTang/Diving-into-the-Fusion-of-Monocular-Priors-for-Generalized-Stereo-Matching
    '''
    """
    def __init__(self, offsets=None):
        super(LBPEncoder, self).__init__()
        offsets = [(-5,-5), (5,5), (5,-5), (-5,5), (-3,0), (3,0), (0,-3), (0,3)] if offsets is None else offsets
        self.lbp_neighbor_offsets = np.array(offsets)

        self._build_lbp_kernel()
        self.sigmoid = nn.Sigmoid()

    def _build_lbp_kernel(self):
        # Determine the kernel size based on the maximum offset
        self.num_neighbors = len(self.lbp_neighbor_offsets)
        self.max_offset = int(np.abs(self.lbp_neighbor_offsets).max())
        self.kernel_size = 2 * self.max_offset + 1
        self.padding = self.max_offset

        # Initialize the convolution layer for depthwise convolution
        self.lbp_conv = nn.Conv2d(
            in_channels=1,
            out_channels=self.num_neighbors,
            kernel_size=self.kernel_size,
            padding=self.padding,
            padding_mode="replicate",
            bias=False,
            groups=1  # Since in_channels=1, groups=1 makes it depthwise
        )

        self.lbp_weight = torch.zeros(self.num_neighbors, 1,
                                    self.kernel_size, self.kernel_size).float()
        center_y, center_x = self.max_offset, self.max_offset
        for idx, (dy, dx) in enumerate(self.lbp_neighbor_offsets):
            # Compute the position in the kernel for the neighbor
            y, x = center_y + dy, center_x + dx
            if 0 <= y < self.kernel_size and 0 <= x < self.kernel_size:
                self.lbp_weight[idx, 0, y, x] = 1.0
                self.lbp_weight[idx, 0, center_y, center_x] = -1.0
            else:
                raise ValueError(f"Offset ({dy}, {dx}) is out of kernel bounds.")

        # Assign the weight to the convolution layer
        self.lbp_conv.weight = nn.Parameter(self.lbp_weight)
        self.lbp_conv.weight.requires_grad = False  # Ensure weights are not updated during training

    def forward(self, img):
        """
        Parameters:
            img (torch.Tensor): Grayscale image tensor of shape [N, 1, H, W].
        Returns:
            torch.Tensor: Modified LBP image of shape [N, C, H, W].
        """
        with torch.no_grad():
            # Apply convolution to compute differences directly
            differences = self.lbp_conv(img)  # Shape: [1, N, H, W] due to padding

            # Apply sigmoid to the differences to get encoding values between 0 and 1
            encoding = self.sigmoid(differences)  # Shape: [1, N, H, W]
        return encoding


# 局部二进制细化
class LBPFusion(nn.Module):
    def __init__(self, lbp_dim=8, norm_fn='batch'):
        super(LBPFusion, self).__init__()
        self.norm_fn = norm_fn

        self.conv1 = nn.Sequential(
            nn.Conv2d(lbp_dim*2, lbp_dim*2, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(lbp_dim*2, lbp_dim*2, kernel_size=3, padding=1, bias=True)
        )
        down_dim = 64 if lbp_dim * 2 < 64 else 128
        self.down = nn.Sequential(
            ResidualBlock(lbp_dim*2, down_dim, self.norm_fn, stride=2),
            ResidualBlock(down_dim, 128, self.norm_fn, stride=1)
        )
        self.up = nn.ConvTranspose2d(128, lbp_dim*2, kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(lbp_dim*4, lbp_dim, kernel_size=3, padding=1, bias=False),
            nn.Softplus(),
            nn.Conv2d(lbp_dim, 2, kernel_size=1, padding=0, bias=False),
            nn.Softplus()
        )

    def forward(self, depth, lbp_depth, lbp_mono):
        x1 = self.conv1(torch.cat([lbp_depth, lbp_mono], dim=1))
        x2 = F.interpolate(self.up(self.down(x1)), size=x1.shape[-2:], mode='bilinear', align_corners=False)
        beta_paras = self.conv2(torch.cat([x1, x2], dim=1)) + 1  # enforcing alpha>=1, beta>=1

        # build Beta distribution
        with torch.amp.autocast('cuda', enabled=False):
            alpha, beta = torch.split(beta_paras.float(), 1, dim=1)
            distribution = Beta(alpha, beta)

            if self.training:
                modulation = distribution.rsample()
            else:
                modulation = distribution.mean

            modulation = modulation.half()

        return F.relu(depth * (1 + modulation), inplace=True)


# 全局仿射变换细化
class GATFusion(nn.Module):
    def __init__(self, gat_dim=32):
        super(GATFusion, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(2, gat_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(gat_dim), nn.ReLU(inplace=True),
            nn.Conv2d(gat_dim, gat_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(gat_dim), nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Conv2d(gat_dim, 2, kernel_size=3, padding=1, bias=True)


    def forward(self, depth, mono):
        x = self.conv1(torch.cat((depth, mono), dim=1))
        aff_paras = self.conv2(x)

        scale, shift = torch.split(aff_paras, 1, dim=1)

        return mono * scale + shift
