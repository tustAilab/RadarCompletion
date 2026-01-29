import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math

from ..common import *

# 模块父类
class SubModule(nn.Module):
    def __init__(self):
        super(SubModule, self).__init__()

    def _concat(self, fd, fe, dim=1, size=None):
        if size is not None:
            fd = F.interpolate(
                fd, size=size, mode='bilinear', align_corners=True) if fd.shape[-2:] != size else fd
            fe = F.interpolate(
                fe, size=size, mode='bilinear', align_corners=True) if fe.shape[-2:] != size else fe

        else:
            _, _, Hd, Wd = fd.shape
            _, _, He, We = fe.shape

            if Hd > He:
                h = Hd - He
                fd = fd[:, :, :-h, :]

            if Wd > We:
                w = Wd - We
                fd = fd[:, :, :, :-w]

        f = torch.cat((fd, fe), dim=dim)

        return f

    # 权重初始化
    def weight_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.Conv3d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

# 卷积门控循环单元
class ConvGRU(SubModule):
    def __init__(self, input_dim, hidden_dim, kernel_size=3, bias=True, num_layers=3):
        super(ConvGRU, self).__init__()
        padding = (kernel_size // 2, kernel_size // 2)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.conv_gates = nn.ModuleList([
            nn.Conv2d(in_channels=input_dim + hidden_dim if i == 0 else hidden_dim*2,
                      out_channels=hidden_dim*2,
                      kernel_size=kernel_size,
                      padding=padding,
                      bias=bias) for i in range(num_layers)
        ])

        self.conv_can = nn.ModuleList([
            nn.Conv2d(in_channels=input_dim + hidden_dim if i == 0 else hidden_dim*2,
                      out_channels=hidden_dim,
                      kernel_size=kernel_size,
                      padding=padding,
                      bias=bias) for i in range(num_layers)
        ])

    def forward(self, input_tensor, context_tensor, h_cur):
        c_r, c_u, c_c = context_tensor

        h_next = []
        for i in range(self.num_layers):
            combined = torch.cat([input_tensor if i == 0 else h_next[-1], h_cur], dim=1)
            combined_conv = self.conv_gates[i](combined)

            gamma, beta = torch.split(combined_conv, self.hidden_dim, dim=1)
            reset_gate = torch.sigmoid(gamma + c_r)
            update_gate = torch.sigmoid(beta + c_u)

            combined = torch.cat([input_tensor if i == 0 else h_next[-1], reset_gate * h_cur], dim=1)
            cc_cnm = self.conv_can[i](combined)
            cnm = torch.tanh(cc_cnm + c_c)

            h_next_layer = (1 - update_gate) * h_cur + update_gate * cnm
            h_next.append(h_next_layer)
            h_cur = h_next_layer

        return h_next[-1]

def upsample(x):
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)

def downsample(x):
    return F.avg_pool2d(x, 2, 2)

# 多级更新GRU模块
class MultiLevelGRU(SubModule):
    def __init__(self, feature_dim, context_dim, hidden_dim, num_layers=2, update_time=6):
        super(MultiLevelGRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.update_time = update_time

        self.conv_cont = nn.ModuleList([
            nn.Conv2d(in_channels=context_dim[i],
                      out_channels=hidden_dim[i]*3,
                      kernel_size=3,
                      padding=1, bias=True) for i in range(len(context_dim))
        ])

        self.gru32 = ConvGRU(feature_dim[2]+self.hidden_dim[2], self.hidden_dim[2], num_layers=num_layers)
        self.gru16 = ConvGRU(feature_dim[1]+self.hidden_dim[1]+self.hidden_dim[1], self.hidden_dim[1], num_layers=num_layers)
        self.gru8 = ConvGRU(feature_dim[0]+self.hidden_dim[0], self.hidden_dim[0], num_layers=num_layers)

        self.down16 = nn.Conv2d(self.hidden_dim[1], self.hidden_dim[2], kernel_size=3, stride=2, padding=1, bias=True)
        self.down8 = nn.Conv2d(self.hidden_dim[0], self.hidden_dim[1], kernel_size=3, stride=2, padding=1, bias=True)

        self.up32 = nn.ConvTranspose2d(self.hidden_dim[2], self.hidden_dim[1], kernel_size=3, stride=2, padding=1, bias=True)
        self.up16 = nn.ConvTranspose2d(self.hidden_dim[1], self.hidden_dim[0], kernel_size=3, stride=2, padding=1, bias=True)

    def _init_hidden(self, input_tensor, hidden_dim):
        b, _, h, w = input_tensor.shape
        return Variable(torch.zeros(b, hidden_dim, h, w)).to(input_tensor)

    def forward(self, features, contexts, h8=None, h16=None, h32=None): # 1/(8,16,32)尺寸
        h = [h8, h16, h32] # 隐藏状态
        for i in range(len(h)): # 初始化
            if h[i] is not None:
                raise NotImplementedError()
            else:
                h[i] = self._init_hidden(features[i], self.hidden_dim[i])

        c = []
        for i, context in enumerate(contexts):
            c.append(list(
                torch.chunk(self.conv_cont[i](context), chunks=len(self.hidden_dim), dim=1)
            ))

        hidden_flow = []
        for i in range(self.update_time):
            h[2] = self.gru32(self._concat(features[2], self.down16(h[1]), size=(h[2].shape[-2:])), c[2], h[2])
            h[1] = self.gru16(self._concat(
                features[1], self._concat(self.up32(h[2]), self.down8(h[0]), size=(h[1].shape[-2:]))), c[1], h[1])
            h[0] = self.gru8(self._concat(features[0], self.up16(h[1]), size=(h[0].shape[-2:])), c[0], h[0])

            hidden_flow.append(h[0]) # [b,128,h/8,w/8]*t

        return hidden_flow
