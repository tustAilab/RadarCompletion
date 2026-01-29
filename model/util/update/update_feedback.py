import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

from ..common import *

# 卷积门控循环单元
class ConvGRU(SubModule):
    def __init__(self, input_dim, hidden_dim, kernel_size=3, bias=True, num_layers=2):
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

class GeometryAda(SubModule):
    def __init__(self, dep_dim, geom_dim, hidden_dim, num_layers=2, update_time=6):
        super(GeometryAda, self).__init__()
        self.hidden_dim = hidden_dim
        self.update_time = update_time

        self.conv_geom = nn.Conv2d(geom_dim, hidden_dim*3, kernel_size=3, stride=1, padding=1, bias=True)

        self.gru = ConvGRU(dep_dim, self.hidden_dim, num_layers=num_layers)

    def _init_hidden(self, input_tensor, hidden_dim):
        b, _, h, w = input_tensor.shape
        return Variable(torch.zeros(b, hidden_dim, h, w)).to(input_tensor)

    def forward(self, depth, geom, h=None):
        if h is not None: # 初始化
            raise NotImplementedError()
        else:
            h = self._init_hidden(depth, self.hidden_dim)

        gs = list(torch.chunk(self.conv_geom(geom), chunks=len(self.hidden_dim), dim=1))

        hidden_flow = []
        for i in range(self.update_time):
            h = self.gru(depth, gs, h)
            hidden_flow.append(h[0])

        return hidden_flow
