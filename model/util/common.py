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


class BasicConv(nn.Module):
    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, bn=True, relu=True, **kwargs):
        super(BasicConv, self).__init__()

        self.relu = relu
        self.use_bn = bn
        if is_3d: # 3d
            if deconv:
                self.conv = nn.ConvTranspose3d(in_channels, out_channels, bias=False, **kwargs)
            else:
                self.conv = nn.Conv3d(in_channels, out_channels, bias=False, **kwargs)
            self.bn = nn.BatchNorm3d(out_channels)
        else: # 2d
            if deconv:
                self.conv = nn.ConvTranspose2d(in_channels, out_channels, bias=False, **kwargs)
            else:
                self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
            self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        if self.use_bn:
            x = self.bn(x)
        if self.relu:
            x = nn.LeakyReLU()(x) #, inplace=True) # LeakyReLU
        return x


class Conv2x(nn.Module):
    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, concat=True, keep_concat=True, bn=True, relu=True, keep_dispc=False):
        super(Conv2x, self).__init__()
        self.concat = concat
        self.is_3d = is_3d
        if deconv and is_3d:
            kernel = (4, 4, 4)
        elif deconv:
            kernel = 4
        else:
            kernel = 3

        if deconv and is_3d and keep_dispc:
            kernel = (1, 4, 4)
            stride = (1, 2, 2)
            padding = (0, 1, 1)
            self.conv1 = BasicConv(in_channels, out_channels, deconv, is_3d, bn=True, relu=True, kernel_size=kernel, stride=stride, padding=padding)
        else:
            self.conv1 = BasicConv(in_channels, out_channels, deconv, is_3d, bn=True, relu=True, kernel_size=kernel, stride=2, padding=1)

        if self.concat:
            mul = 2 if keep_concat else 1
            self.conv2 = BasicConv(out_channels*2, out_channels*mul, False, is_3d, bn, relu, kernel_size=3, stride=1, padding=1)
        else:
            self.conv2 = BasicConv(out_channels, out_channels, False, is_3d, bn, relu, kernel_size=3, stride=1, padding=1)

    def forward(self, x, rem):
        x = self.conv1(x)
        if x.shape != rem.shape:
            x = F.interpolate(x, size=(rem.shape[-2], rem.shape[-1]), mode='nearest')
        if self.concat:
            x = torch.cat((x, rem), 1)
        else:
            x = x + rem
        x = self.conv2(x)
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


def regression_topk(dist, dep_samples, k):
    _, ind = dist.sort(1, True)
    pool_ind = ind[:, :k]
    dist = torch.gather(dist, 1, pool_ind)
    prob = F.softmax(dist, 1)
    dep_samples = torch.gather(dep_samples, 1, pool_ind)
    pred = torch.sum(dep_samples * prob, dim=1, keepdim=True)
    return pred # [b,1,h/4,w/4]


def hierarchical_normal(dep, scale_num=128, max_dep=20, beta=1):
    assert len(dep.shape) == 4
    dep = torch.clamp(dep, min=0, max=max_dep)

    hierarch = []
    for i in range(scale_num):
        alpha = max_dep / scale_num * i
        dep_ = torch.exp(-1 * torch.pow(dep - alpha, 2) / beta) # [b,c,h,w]
        hierarch.append(dep_)
    hierarch = torch.stack(hierarch, dim=2) # [b,c,s,h,w]

    return hierarch


def inverse_argmax(inds, d_channels, sigma=1.0):
    b, _, h, w = inds.shape
    coords = torch.arange(d_channels, device=inds.device).view(1, d_channels, 1, 1)
    expanded_inds = inds # [b, 1, h, w]
    diff = coords - expanded_inds # [b, d, h, w]
    prob = torch.exp(-0.5 * (diff ** 2) / (sigma ** 2))
    prob = prob / prob.sum(dim=1, keepdim=True)
    return prob


def context_upsample(depth_low, up_weights, align_corners=True):
    assert len(depth_low.shape) == 4
    b, c, h, w = depth_low.shape

    depth_unfold = F.unfold(depth_low.reshape(b, c, h, w), 3, 1, 1).reshape(b, -1, h, w) # [b,9,h/4,w/4]
    depth_unfold = F.interpolate(depth_unfold, up_weights.shape[-2:], mode='bilinear', align_corners=align_corners) # [b,9,h,w]

    depth = (depth_unfold * up_weights).sum(1, keepdim=True) # [b,1,h,w]

    return depth
