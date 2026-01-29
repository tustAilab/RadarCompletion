import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv
import torchvision

model_path = {
    'resnet18': 'model/backbone/resnet/resnet18.pth',
    'resnet34': 'model/backbone/resnet/resnet34.pth'
}

def get_resnet18(pretrained=True):
    net = torchvision.models.resnet18(weights=None)
    if pretrained:
        state_dict = torch.load(model_path['resnet18'])
        net.load_state_dict(state_dict)

    return net

def get_resnet34(pretrained=True):
    net = torchvision.models.resnet34(weights=None)
    if pretrained:
        state_dict = torch.load(model_path['resnet34'])
        net.load_state_dict(state_dict)

    return net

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
            elif Hd < He:
                h = He - Hd
                fe = fe[:, :, :-h, :]

            if Wd > We:
                w = Wd - We
                fd = fd[:, :, :, :-w]
            elif Wd < We:
                w = We - Wd
                fe = fe[:, :, :, :-w]

        f = torch.cat((fd, fe), dim=dim)

        return f

    # 权重初始化 注意：不处理基础模型
    def weight_init(self, exception='fundamental'):
        for name, m in  self.named_modules():
            if exception in name:
                continue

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

# 基本卷积块，输入通道，输出通道，转置卷积，是否3d卷积，批归一化，LeakyReLU，其它参数
class BasicConv(nn.Module):
    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, bn=True, relu=True, **kwargs):
        super(BasicConv, self).__init__()

        self.relu = relu
        self.use_bn = bn
        if is_3d: # 3d
            if deconv: # 转置卷积
                self.conv = nn.ConvTranspose3d(in_channels, out_channels, bias=False, **kwargs) # 3d转置卷积
            else: # 3d卷积
                self.conv = nn.Conv3d(in_channels, out_channels, bias=False, **kwargs) # 3d卷积
            self.bn = nn.BatchNorm3d(out_channels) # 3d批归一化
        else: # 2d
            if deconv: # 转置卷积
                self.conv = nn.ConvTranspose2d(in_channels, out_channels, bias=False, **kwargs) # 2d转置卷积
            else: # 2d卷积
                self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs) # 2d卷积
            self.bn = nn.BatchNorm2d(out_channels) # 2d批归一化

    def forward(self, x):
        x = self.conv(x) # 2d或3d或转置卷积
        if self.use_bn:
            x = self.bn(x) # 2d或3d批归一化
        if self.relu:
            x = nn.LeakyReLU()(x) #, inplace=True) # LeakyReLU
        return x

# 拼接块，输入通道，输出通道，转置卷积，是否3d卷积，拼接或残差连接，保持拼接，批归一化，LeakyReLU，保持视差尺寸
class Conv2x(nn.Module):
    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, concat=True, keep_concat=True, bn=True, relu=True, keep_dispc=False):
        super(Conv2x, self).__init__()
        self.concat = concat
        self.is_3d = is_3d
        if deconv and is_3d: # 3d转置卷积
            kernel = (4, 4, 4) # 卷积核
        elif deconv: # 2d转置卷积
            kernel = 4 # 卷积核
        else: # 2d或3d卷积
            kernel = 3 # 卷积核

        if deconv and is_3d and keep_dispc: # 3d转置卷积，保持视差尺寸，(B,C,D,H,W)
            kernel = (1, 4, 4) # 卷积核
            stride = (1, 2, 2) # 步长
            padding = (0, 1, 1)
            self.conv1 = BasicConv(in_channels, out_channels, deconv, is_3d, bn=True, relu=True, kernel_size=kernel, stride=stride, padding=padding) # 基本卷积块，3d转置卷积，尺寸*2(除视差维度)
        else: # 默认，调用：2d转置卷积，(B,C,H,W)
            self.conv1 = BasicConv(in_channels, out_channels, deconv, is_3d, bn=True, relu=True, kernel_size=kernel, stride=2, padding=1) # 基本卷积块，尺寸*2，调用：2d转置卷积

        if self.concat: # 拼接，默认，调用：2d卷积，尺寸不变
            mul = 2 if keep_concat else 1 # 若保持拼接，输出通道*2，否则*1
            self.conv2 = BasicConv(out_channels*2, out_channels*mul, False, is_3d, bn, relu, kernel_size=3, stride=1, padding=1) # 基本卷积块，调用：2d卷积，尺寸不变
        else: # 残差连接
            self.conv2 = BasicConv(out_channels, out_channels, False, is_3d, bn, relu, kernel_size=3, stride=1, padding=1) # 基本卷积块，尺寸不变

    def forward(self, x, rem):
        x = self.conv1(x) # 2d转置卷积，尺寸*2
        if x.shape != rem.shape: # 两个张量尺寸不一致
            x = F.interpolate(x, size=(rem.shape[-2], rem.shape[-1]), mode='nearest') # 最近邻插值x到rem的形状
        if self.concat: # 拼接，默认
            x = torch.cat((x, rem), 1) # 在通道维度连接x和rem
        else: # 残差连接
            x = x + rem
        x = self.conv2(x) # 默认拼接，调用：2d卷积，尺寸不变
        return x

def spconv_bn_relu(ch_in, ch_out, kernel, stride=1, padding=0, bn=True, relu=True):
    assert (kernel % 2) == 1, 'only odd kernel is supported but kernel = {}'.format(kernel)

    layers = []
    layers.append(spconv.SparseConv2d(ch_in, ch_out, kernel, stride, padding, bias=not bn))
    if bn:
        layers.append(spconv.SparseBatchNorm(ch_out))
    if relu:
        layers.append(spconv.SparseReLU(inplace=True))

    layers = nn.Sequential(*layers)

    return layers

def spconvt_bn_relu(ch_in, ch_out, kernel, stride=1, padding=0, bn=True, relu=True):
    assert (kernel % 2) == 1, 'only odd kernel is supported but kernel = {}'.format(kernel)

    layers = []
    layers.append(spconv.SparseConvTranspose2d(ch_in, ch_out, kernel, stride, padding, bias=not bn))
    if bn:
        layers.append(spconv.SparseBatchNorm(ch_out))
    if relu:
        layers.append(spconv.SparseReLU(inplace=True))

    layers = nn.Sequential(*layers)

    return layers

def conv_bn_relu(ch_in, ch_out, kernel, stride=1, padding=0, groups=1, bn=True, relu=True):
    assert (kernel % 2) == 1, 'only odd kernel is supported but kernel = {}'.format(kernel)

    layers = []
    layers.append(nn.Conv2d(ch_in, ch_out, kernel, stride, padding, groups=groups, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm2d(ch_out))
    if relu:
        layers.append(nn.LeakyReLU(0.2, inplace=False))

    layers = nn.Sequential(*layers)

    return layers

def convt_bn_relu(ch_in, ch_out, kernel, stride=1, padding=0, output_padding=0, bn=True, relu=True):
    assert (kernel % 2) == 1, 'only odd kernel is supported but kernel = {}'.format(kernel)

    layers = []
    layers.append(nn.ConvTranspose2d(ch_in, ch_out, kernel, stride, padding, output_padding, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm2d(ch_out))
    if relu:
        layers.append(nn.LeakyReLU(0.2, inplace=False))

    layers = nn.Sequential(*layers)

    return layers

def uibconv_bn_relu(ch_in, ch_out, kernel, stride=1, padding=0, groups=1, bn=True, relu=True, expand_ratio=2):
    assert (kernel % 2) == 1, 'only odd kernel is supported but kernel = {}'.format(kernel)
    expand_filters = ch_in * expand_ratio

    layers = []
    layers.append(nn.Conv2d(ch_in, ch_in, kernel, 1, padding, groups=ch_in, bias=not bn))
    layers.append(nn.Conv2d(ch_in, expand_filters, 1, 1, 0, groups=1, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm2d(expand_filters))
    if relu:
        layers.append(nn.LeakyReLU(0.2, inplace=False))
    layers.append(nn.Conv2d(expand_filters, expand_filters, kernel, stride, padding, groups=expand_filters, bias=not bn))
    layers.append(nn.Conv2d(expand_filters, ch_out, 1, 1, 0, groups=1, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm2d(ch_out))
    if relu:
        layers.append(nn.LeakyReLU(0.2, inplace=False))

    layers = nn.Sequential(*layers)

    return layers

def conv3d_bn_relu(ch_in, ch_out, kernel, stride=1, padding=0, bn=True, relu=True):
    assert (kernel % 2) == 1, 'only odd kernel is supported but kernel = {}'.format(kernel)

    layers = []
    layers.append(nn.Conv3d(ch_in, ch_out, kernel, stride, padding, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm3d(ch_out))
    if relu:
        layers.append(nn.LeakyReLU(0.2, inplace=False))

    layers = nn.Sequential(*layers)

    return layers

def convt3d_bn_relu(ch_in, ch_out, kernel, stride=1, padding=0, output_padding=0, bn=True, relu=True):
    assert (kernel % 2) == 1, 'only odd kernel is supported but kernel = {}'.format(kernel)

    layers = []
    layers.append(nn.ConvTranspose3d(ch_in, ch_out, kernel, stride, padding, output_padding, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm3d(ch_out))
    if relu:
        layers.append(nn.LeakyReLU(0.2, inplace=False))

    layers = nn.Sequential(*layers)

    return layers

# top-k深度回归，在深度维度取两个分布最大值做回归
def regression_topk(dist, dep_samples, k): # 输入深度分布[b,d/4,h/4,w/4]，深度序列体积[b,d/4,h/4,w/4]，k=2
    _, ind = dist.sort(1, True) # 在深度维度对深度分布降序排序，输出索引张量，[b,d/4,h/4,w/4]
    pool_ind = ind[:, :k] # 获得前两个分布值的索引，[b,2,h/4,w/4]
    dist = torch.gather(dist, 1, pool_ind) # 在深度维度按照索引查找深度分布，[b,2,h/4,w/4]
    prob = F.softmax(dist, 1) # 概率体积，在深度维度对前两个分布值做softmax，[b,2,h/4,w/4]
    dep_samples = torch.gather(dep_samples, 1, pool_ind) # 对应深度级别，在深度维度按照指定索引查找深度序列，[b,2,h/4,w/4]
    pred = torch.sum(dep_samples * prob, dim=1, keepdim=True) # 回归深度，深度级别*概率体积，在深度维度累和，[b,1,h/4,w/4]
    return pred # [b,1,h/4,w/4]

# 分层归一化
def hierarchical_normal(dep, scale_num=128, max_dep=20, beta=1):
    assert len(dep.shape) == 4
    dep = torch.clamp(dep, min=0, max=max_dep)

    hierarch = []
    for i in range(scale_num):
        alpha = max_dep / scale_num * i # 分布均值
        dep_ = torch.exp(-1 * torch.pow(dep - alpha, 2) / beta) # [b,c,h,w]
        hierarch.append(dep_)
    hierarch = torch.stack(hierarch, dim=2) # [b,c,s,h,w]

    return hierarch

# argmax逆变换，从离散到连续，使用高斯分布模拟连续分布
def inverse_argmax(inds, d_channels, sigma=1.0): # [b,1,h,w]->[b,d,h,w]高斯概率体积
    b, _, h, w = inds.shape
    coords = torch.arange(d_channels, device=inds.device).view(1, d_channels, 1, 1)
    expanded_inds = inds # [b, 1, h, w]
    diff = coords - expanded_inds # [b, d, h, w]
    prob = torch.exp(-0.5 * (diff ** 2) / (sigma ** 2))
    prob = prob / prob.sum(dim=1, keepdim=True)
    return prob

# 上下文上采样
def context_upsample(depth_low, up_weights, align_corners=True):
    assert len(depth_low.shape) == 4
    b, c, h, w = depth_low.shape

    depth_unfold = F.unfold(depth_low.reshape(b, c, h, w), 3, 1, 1).reshape(b, -1, h, w) # [b,9,h/4,w/4]
    depth_unfold = F.interpolate(depth_unfold, up_weights.shape[-2:], mode='bilinear', align_corners=align_corners) # [b,9,h,w]

    depth = (depth_unfold * up_weights).sum(1, keepdim=True) # [b,1,h,w]

    return depth
