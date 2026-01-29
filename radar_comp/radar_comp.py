import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from scipy.optimize import minimize

from model.util.common import *
from model.util.geometry import GATFusion
from model.backbone.depth_anything_v2.dpt import DepthAnythingV2
from model.refine.modulated_deform_conv_func import ModulatedDeformConvFunction as dcn_v2_conv

def resize(tensor, target=None, size=None, mode='bilinear', align_corners=False):
    size = target.shape[-2:] if size == None else size

    if tensor.shape[-2:] == size:
        return tensor
    else:
        if mode == 'nearest':
            return F.interpolate(tensor, size=size, mode=mode)
        else:
            return F.interpolate(tensor, size=size, mode=mode, align_corners=align_corners)

# DepthAnythingV2 fundamental model
class Fundamental(SubModule):
    def __init__(self, args, encoder, pretrained=True):
        super(Fundamental, self).__init__()
        self.args = args
        self.pretrained = pretrained
        self.encoder = encoder

        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11],
            'vitl': [4, 11, 17, 23],
            'vitg': [9, 19, 29, 39]
        }
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        self.out_channels = model_configs[self.encoder]['out_channels']

        model = DepthAnythingV2(**model_configs[self.encoder])

        if self.pretrained:
            # https://github.com/DepthAnything/Depth-Anything-V2?tab=readme-ov-file#pre-trained-models
            model.load_state_dict(torch.load(f'model/backbone/depth_anything_v2/checkpoints/depth_anything_v2_{self.encoder}.pth'), strict=True)

        self.backbone = model.pretrained
        self.decode_head = model.depth_head

        del model

    def forward(self, x): # rgb
        h, w = x.shape[-2:]
        patch_h, patch_w = math.ceil(h/14), math.ceil(w/14)
        img = resize(x, size=(patch_h*14, patch_w*14), mode='bilinear')
        img_features = self.backbone.get_intermediate_layers(img, self.intermediate_layer_idx[self.encoder], return_class_token=True) # 图像编码器
        disp, img_features = self.decode_head(img_features, patch_h, patch_w) # 相对深度解码头，depth：[b,1,h,w]
        disp = resize(disp, size=(h, w), mode='bilinear') # 尺寸对齐

        return disp, img_features # 返回相对视差[b,1,h,w]，多尺度特征[[b,256,h/14*4,w/14*4],[b,512,h/14*2,w/14*2],[b,1024,h/14,w/14],[b,1024,h/14/2,w/14/2]]

# 最小二乘拟合
class LeastSquaresFit(SubModule):
    def __init__(self, args, mode):
        super(LeastSquaresFit, self).__init__()
        self.args = args
        self.mode = mode

    # 线性回归+约束条件
    def linear_optim(self, rel, X, Y, p0, p1): # y=ax+b, (x0,y0), y0>0
        # X, Y = X.cpu().numpy(), Y.cpu().numpy()
        Y = torch.cat((Y, torch.tensor([p0[1]]).to(Y))).cpu().numpy() # 增加映射边界
        X = torch.cat((X, torch.tensor([p0[0]]).to(X))).cpu().numpy()

        def objective(params, x, y): # 目标函数
            a, b = params
            return np.sum((a * x + b - y) ** 2 + ((y - b) / a - x) ** 2)

        def constraint(params, x0, y0): # 约束条件
            a, b = params
            return a * x0 + b - y0

        initial_params = np.array([0.2, 1.0]) # 初始参数
        bounds = [(0, 10), (0, 10)] # 参数范围
        cons = {'type': 'ineq', 'fun': lambda params: constraint(params, p0[0], p0[1])} # 约束条件
        try:
            result = minimize(objective, initial_params, args=(X, Y), method='trust-constr', constraints=cons, bounds=bounds)
        except Exception as e:
            print("linear_optim failed:", e)
            return None, None, False
        S = torch.tensor([[result.x[0]], [result.x[1]]]).to(rel)
        out = S[0] * rel + S[1] # [1,h,w]

        return out, S, True

    def forward(self, rel, sp):
        depth = rel.detach().clone() # 相对深度，[b,1,h,w]
        for i in range(depth.shape[0]): # 在batch维度单独处理张量
            mask = (depth[i] < 255) # 天空先验区域掩码，[1,h,w]
            dep_, sp_ = depth[i], sp[i] # 相对深度，稀疏深度，[1,h,w]
            idx_nnz = torch.nonzero(sp_.view(-1) > 1e-5, as_tuple=False) # 稀疏深度展平为1维，取有效深度的索引，[n]
            A, B = dep_.view(-1)[idx_nnz].squeeze(-1), sp_.view(-1)[idx_nnz].squeeze(-1) # 有效相对深度，有效稀疏深度，[n]
            num_dep = A.shape[0] # 有效深度数量，n
            if num_dep < 16: # 数量太小，跳过初始深度计算
                continue

            if self.mode == 'optimize': # 使用scipy库的最小二乘法
                max_a, max_b = A.max().item(), B.max().item()
                A, B, dep_ = A / max_a, B / max_b, dep_ / max_a # 相对深度，稀疏深度，缩放到[0,1]，[n]
                p0, p1 = (A.min().item(), self.args.min_depth / max_b), (A.max().item(), self.args.max_depth / max_b) # 深度映射的边界点
                result, _, success = self.linear_optim(dep_, A, B, p0, p1)
                if success: depth[i] = result * max_b

            elif self.mode == 'linalg': # 使用torch.linalg的最小二乘法
                A, B = A.unsqueeze(1), B.unsqueeze(1) # [n,1]，[n,1]
                A = torch.cat((A, torch.ones(num_dep, 1).to(A)), dim=1) # 相对深度增加同尺寸的全1张量，[n,2]
                X = torch.linalg.lstsq(A, B).solution.to(depth) # 报错：RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling `cusolverDnCreate(handle)`
                # X = torch.linalg.lstsq(A.cpu(), B.cpu()).solution.to(depth) # @@在cpu上计算最小二乘解，满足(||AX-B||F)^2，输出[2]=[w,b]，w是系数值，b是偏置值
                depth[i] = depth[i] * X[0] + X[1] # 初始深度=w*相对深度+b，[b,1,h,w]

            if depth[i].max() < self.args.max_depth: # 处理天空先验区域
                depth[i] = mask * depth[i] + torch.logical_not(mask) * self.args.max_depth

        return depth


class StoDepth_BasicBlock(SubModule):
    expansion = 1

    def __init__(self, prob, m, multFlag, inplanes, planes, stride=1, downsample=None):
        super(StoDepth_BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride
        self.prob = prob
        self.m = m
        self.multFlag = multFlag

    def forward(self, x):
        identity = x.clone()

        if self.training:
            if torch.equal(self.m.sample(), torch.ones(1)):
                self.conv1.weight.requires_grad = True
                self.conv2.weight.requires_grad = True

                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.conv2(out)
                out = self.bn2(out)

                if self.downsample is not None:
                    identity = self.downsample(x)

                out += identity
            else:
                # Resnet does not use bias terms
                self.conv1.weight.requires_grad = False
                self.conv2.weight.requires_grad = False

                if self.downsample is not None:
                    identity = self.downsample(x)

                out = identity
        else:
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)
            out = self.bn2(out)

            if self.downsample is not None:
                identity = self.downsample(x)

            if self.multFlag:
                out = self.prob * out + identity
            else:
                out = out + identity

        out = self.relu(out)

        return out

# https://ieeexplore.ieee.org/abstract/document/10947624/
# 尺度适应注意力，大尺度空间，小尺度通道
class ScaleAdaAtten(SubModule):
    def __init__(self, input_planes, pooling='gap'):
        super(ScaleAdaAtten, self).__init__()
        self.pooling = pooling

        if pooling == 'gap':
            self.avg_pool = nn.AdaptiveAvgPool2d(1)

            self.fc = nn.Sequential(
                nn.Conv2d(input_planes, input_planes, kernel_size=1, stride=1, padding=0, bias=False),
                nn.Sigmoid()
            )

        elif pooling == 'lap':
            kernel_size = 16
            self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=kernel_size)
            self.max_pool = nn.MaxPool2d(kernel_size=kernel_size, stride=kernel_size)

            self.conv = nn.Sequential(
                nn.Conv2d(input_planes*2, input_planes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Sigmoid()
            )

    def forward(self, x):
        if self.pooling == 'gap':
            pool_out = self.avg_pool(x)
            weight = self.fc(pool_out)

        elif self.pooling == 'lap':
            ap_out = resize(self.avg_pool(x), x, mode='nearest')
            mp_out = resize(self.max_pool(x), x, mode='nearest')
            pool_out = torch.concat((ap_out, mp_out), dim=1)

            weight = self.conv(pool_out)

        return x * weight


class Fusion(SubModule):
    def __init__(self, input_planes, out_planes, pooling='gap'):
        super(Fusion, self).__init__()
        self.half_planes = out_planes

        self.conv = conv_bn_relu(input_planes, out_planes, kernel=3, stride=1, padding=1)
        self.saa = ScaleAdaAtten(out_planes, pooling=pooling)

    def forward(self, x, y):
        x = torch.cat((x, y), dim=1)
        x = self.conv(x)
        x = self.saa(x)
        return x


class Concat(SubModule):
    def __init__(self, input_planes, out_planes, pooling=None):
        super(Concat, self).__init__()
        self.conv = conv_bn_relu(input_planes, out_planes, kernel=3, stride=1, padding=1)

    def forward(self, feat, weight):
        weight = torch.cat((feat, weight), dim=1)
        weight = self.conv(weight)
        return weight

# hybrid img+sparse encoder
class HybridEncoder(SubModule):
    def __init__(self, args, bc=16, block=StoDepth_BasicBlock, multFlag=True,
                 layers=(2, 2, 2, 2, 2), norm_layer=nn.BatchNorm2d, fusion=Fusion):
        super(HybridEncoder, self).__init__()
        self.args = args
        self._norm_layer = norm_layer
        in_channels = bc * 2
        self.out_channels = [in_channels * i for i in [1, 2, 4, 8, 8, 8]] # 1、1、1/2、1/4、1/8、1/16

        prob_0_L = (1, 0.5) #@@ self.args.prob
        self.multFlag = multFlag
        self.prob_now = prob_0_L[0]
        self.prob_delta = prob_0_L[0] - prob_0_L[1]
        self.prob_step = self.prob_delta / (sum(layers) - 1)

        self.conv_img = conv_bn_relu(3, self.out_channels[0], kernel=5, stride=1, padding=2)
        self.conv_sp = conv_bn_relu(1, self.out_channels[0], kernel=5, stride=1, padding=2)

        self.inplanes = self.out_channels[0]
        self.layer1_img, self.layer1_sp = self._make_layer(block, self.out_channels[1], layers[0], stride=1)
        self.fusion1 = fusion(self.out_channels[1]*2, self.out_channels[1], pooling='lap')

        self.inplanes = self.out_channels[1] * block.expansion
        self.layer2_img, self.layer2_sp = self._make_layer(block, self.out_channels[2], layers[1], stride=2)
        self.fusion2 = fusion(self.out_channels[2]*2, self.out_channels[2], pooling='lap')

        self.inplanes = self.out_channels[2] * block.expansion
        self.layer3_img, self.layer3_sp = self._make_layer(block, self.out_channels[3], layers[2], stride=2)
        self.fusion3 = fusion(self.out_channels[3]*2, self.out_channels[3], pooling='lap')

        self.inplanes = self.out_channels[3] * block.expansion
        self.layer4_img, self.layer4_sp = self._make_layer(block, self.out_channels[4], layers[3], stride=2)
        self.fusion4 = fusion(self.out_channels[4]*2, self.out_channels[4], pooling='gap')

        self.inplanes = self.out_channels[4] * block.expansion
        self.layer5_img, self.layer5_sp = self._make_layer(block, self.out_channels[5], layers[4], stride=2)
        self.fusion5 = fusion(self.out_channels[5]*2, self.out_channels[5], pooling='gap')

    def _make_layer(self, block, planes, blocks, stride=1, dual_layers=True):
        norm_layer = self._norm_layer
        img_downsample, depth_downsample = None, None
        if stride != 1 or self.inplanes != planes * block.expansion:
            img_downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, padding=0, bias=False),
                norm_layer(planes * block.expansion),
            ) if dual_layers else None
            depth_downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, padding=0, bias=False),
                norm_layer(planes * block.expansion),
            )

        m = torch.distributions.bernoulli.Bernoulli(torch.Tensor([self.prob_now]))
        if dual_layers: img_layers = [block(self.prob_now, m, self.multFlag, self.inplanes, planes, stride, img_downsample)]
        depth_layers = [block(self.prob_now, m, self.multFlag, self.inplanes, planes, stride, depth_downsample)]
        self.prob_now = self.prob_now - self.prob_step
        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            m = torch.distributions.bernoulli.Bernoulli(torch.Tensor([self.prob_now]))
            if dual_layers: img_layers.append(block(self.prob_now, m, self.multFlag, self.inplanes, planes))
            depth_layers.append(block(self.prob_now, m, self.multFlag, self.inplanes, planes))
            self.prob_now = self.prob_now - self.prob_step

        if dual_layers: return nn.Sequential(*img_layers), nn.Sequential(*depth_layers)
        else: return nn.Sequential(*depth_layers)

    def forward(self, img, sp):
        c0_sp = self.conv_sp(sp) # [b,1,h,w]->[b,32,h,w]
        c0_img = self.conv_img(img) # [b,3,h,w]->[b,32,h,w]

        c1_sp = self.layer1_sp(c0_sp) # [b,32,h,w]->[b,64,h,w]
        c1_img = self.layer1_img(c0_img) # [b,32,h,w]->[b,64,h,w]
        c1_sp_dyn = self.fusion1(c1_sp, c1_img) # [b,64,h,w]

        c2_sp = self.layer2_sp(c1_sp_dyn) # [b,64,h,w]->[b,128,h/2,w/2]
        c2_img = self.layer2_img(c1_img) # [b,64,h,w]->[b,128,h/2,w/2]
        c2_sp_dyn = self.fusion2(c2_sp, c2_img) # [b,128,h/2,w/2]

        c3_sp = self.layer3_sp(c2_sp_dyn) # [b,128,h/2,w/2]->[b,256,h/4,w/4]
        c3_img = self.layer3_img(c2_img) # [b,128,h/2,w/2]->[b,256,h/4,w/4]
        c3_sp_dyn = self.fusion3(c3_sp, c3_img) # [b,256,h/4,w/4]

        c4_sp = self.layer4_sp(c3_sp) # [b,256,h/4,w/4]->[b,512,h/8,w/8]
        c4_img = self.layer4_img(c3_img) # [b,256,h/4,w/4]->[b,512,h/8,w/8]
        c4_sp_dyn = self.fusion4(c4_sp, c4_img) # [b,512,h/8,w/8]

        c5_sp = self.layer5_sp(c4_sp) # [b,512,h/8,w/8]->[b,1024,h/16,w/16]
        c5_img = self.layer5_img(c4_img) # [b,512,h/8,w/8]->[b,1024,h/16,w/16]
        c5_sp_dyn = self.fusion5(c5_sp, c5_img) # [b,1024,h/16,w/16]

        return c0_img, c1_sp_dyn, c2_sp_dyn, c3_sp_dyn, c4_sp_dyn, c5_sp_dyn


class BasicBlock(SubModule):
    expansion = 1
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, norm_layer=None, act=True):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride
        self.act = act

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        if self.act:
            out = self.relu(out)
        return out


class BasicDepthEncoder(SubModule):
    def __init__(self, kernel_size, block=BasicBlock, bc=16, norm_layer=nn.BatchNorm2d):
        super(BasicDepthEncoder, self).__init__()
        self._norm_layer = norm_layer
        self.kernel_size = kernel_size
        self.num = kernel_size*kernel_size - 1
        self.idx_ref = self.num // 2

        self.convd1 = conv_bn_relu(1, bc * 2, kernel=3, stride=1, padding=1)
        self.convd2 = conv_bn_relu(bc * 2, bc * 2, kernel=3, stride=1, padding=1)

        self.convf1 = conv_bn_relu(bc * 2, bc * 2, kernel=3, stride=1, padding=1)
        self.convf2 = conv_bn_relu(bc * 2, bc * 2, kernel=3, stride=1, padding=1)

        self.conv = conv_bn_relu(bc * 4, bc * 4, kernel=3, stride=1, padding=1)
        self.ref = block(bc * 4, bc * 4, norm_layer=norm_layer, act=False)

        self.conv_weight = nn.Conv2d(bc * 4, self.kernel_size**2, kernel_size=1, stride=1, padding=0)
        self.conv_offset = nn.Conv2d(bc * 4, 2*(self.kernel_size**2 - 1), kernel_size=1, stride=1, padding=0)

    def forward(self, depth, context):
        B, _, H, W = depth.shape

        d1 = self.convd1(depth) # [b,1,h,w]->[b,32,h,w]
        d2 = self.convd2(d1) # [b,32,h,w]

        f1 = self.convf1(context) # [b,32,h,w]
        f2 = self.convf2(f1) # [b,32,h,w]

        input_feat = torch.cat((d2, f2), dim=1)
        input_feat = self.conv(input_feat) # [b,64,h,w]
        feature = self.ref(input_feat) # [b,64,h,w]

        weight = torch.sigmoid(self.conv_weight(feature)) # [b,64,h,w]->[b,9,h,w]
        offset = self.conv_offset(feature) # [b,64,h,w]->[b,16,h,w]

        # Add zero reference offset
        offset = offset.view(B, self.num, 2, H, W) # [b,8,2,h,w]
        list_offset = list(torch.chunk(offset, self.num, dim=1)) # [b,1,2,h,w]*8
        list_offset.insert(self.idx_ref, torch.zeros((B, 1, 2, H, W)).type_as(offset)) # [b,1,2,h,w]*9
        offset = torch.cat(list_offset, dim=1).view(B, -1, H, W) # [b,18,h,w]

        return weight, offset


class PostProcessDeconv(SubModule):
    def __init__(self, args, kernel_size):
        super(PostProcessDeconv, self).__init__()
        self.args = args
        self.dkn_residual = True #@@ args.dkn_residual

        self.w = nn.Parameter(torch.ones((1, 1, kernel_size, kernel_size)))
        self.b = nn.Parameter(torch.zeros(1))
        self.stride = 1
        self.padding = int((kernel_size - 1) / 2)
        self.dilation = 1
        self.deformable_groups = 1
        self.im2col_step = 64

    def forward(self, depth, weight, offset):
        if self.dkn_residual:
            weight = weight - torch.mean(weight, 1).unsqueeze(1).expand_as(weight)
        else:
            weight = weight / torch.sum(weight, 1).unsqueeze(1).expand_as(weight)

        with torch.amp.autocast('cuda', enabled=False):
            offset, weight = offset.to(depth), weight.to(depth)
            output = dcn_v2_conv.apply(
                depth, offset, weight, self.w, self.b, self.stride, self.padding,
                self.dilation, 1, self.deformable_groups, self.im2col_step)

        if self.dkn_residual:
            output = output + depth

        return output # [b,1,h,w]


class RadarComp(SubModule):
    def __init__(self, args):
        super(RadarComp, self).__init__()
        self.args = args
        self.depth_norm = False
        self.dep_max = self.args.max_depth
        bc = 16 #@@ args.bc # 4-s, 8-b, 16-l

        self.args.conf_prop = True
        self.args.init_scailing = True
        self.args.preserve_input = True

        # 图像编/解码器
        self.encoder = 'vitl' # 'vits' or 'vitb' or 'vitl'
        assert self.encoder in ['vits', 'vitb', 'vitl']
        self.fundamental = Fundamental(self.args, self.encoder, pretrained=True)
        # img_channels = self.fundamental.out_channels # 1/4、1/8、1/16、1/32

        # 微调基础模型
        if self.args.efficient_tuning == 'bias':
            print("Bias Tuning !!!")
            for name, param in self.fundamental.backbone.named_parameters():
                if not 'bias' in name:
                    param.requires_grad = False
            for name, param in self.fundamental.decode_head.named_parameters():
                if not 'bias' in name:
                    param.requires_grad = False

        elif self.args.efficient_tuning == 'freeze':
            print("Monodcular Depth Model FREEZE !!!")
            for name, param in self.fundamental.backbone.named_parameters():
                param.requires_grad = False
            for name, param in self.fundamental.decode_head.named_parameters():
                param.requires_grad = False

        # 最小二乘拟合
        self.lsf = LeastSquaresFit(self.args, 'linalg')

        # 混合编码器
        self.hy_encoder = HybridEncoder(self.args, bc)
        hy_channels = self.hy_encoder.out_channels # 1、1、1/2、1/4、1/8、1/16

        # 解码器
        self.layerd = nn.ModuleList([
            convt_bn_relu(hy_channels[5], hy_channels[4], kernel=3, stride=2, padding=1, output_padding=1),
            convt_bn_relu(hy_channels[4], hy_channels[3], kernel=3, stride=2, padding=1, output_padding=1),
            convt_bn_relu(hy_channels[3], hy_channels[2], kernel=3, stride=2, padding=1, output_padding=1),
            convt_bn_relu(hy_channels[2], hy_channels[1], kernel=3, stride=2, padding=1, output_padding=1)
        ])

        # 目标相关更新
        self.proj = nn.ModuleList([
            nn.Sequential(
                conv_bn_relu(hy_channels[4], hy_channels[3], kernel=3, stride=1, padding=1),
                conv_bn_relu(hy_channels[3], hy_channels[2], kernel=3, stride=1, padding=1),
                conv_bn_relu(hy_channels[2], hy_channels[0], kernel=3, stride=1, padding=1)
            ),
            nn.Sequential(
                conv_bn_relu(hy_channels[3], hy_channels[2], kernel=3, stride=1, padding=1),
                conv_bn_relu(hy_channels[2], hy_channels[0], kernel=3, stride=1, padding=1)
            ),
            conv_bn_relu(hy_channels[2], hy_channels[0], kernel=3, stride=1, padding=1),
            conv_bn_relu(hy_channels[1], hy_channels[0], kernel=3, stride=1, padding=1)
        ])

        self.weight_offset = nn.ModuleList([
            BasicDepthEncoder(kernel_size=3, block=BasicBlock, bc=bc, norm_layer=nn.BatchNorm2d)
            for _ in range(4)
        ])

        self.post_process = PostProcessDeconv(args, kernel_size=3)

        # 全局仿射变换细化
        self.gat_refine = GATFusion(gat_dim=32)

        # self.weight_init()

    def forward(self, sample):
        img, sp = sample['rgb'], sample['dep']
        ip = sample['ip']

        pred_inter = []
        mask = torch.sum(sp > 0.0, dim=1, keepdim=True)
        mask = (mask > 0.0).type_as(sp)

        # 图像编/解码器
        disp = self.fundamental(img)[0] # [b,1,h,w]，[[b,256,h/14*4,w/14*4],[b,512,h/14*2,w/14*2],[b,1024,h/14,w/14],[b,1024,h/14/2,w/14/2]]
        rel = torch.clamp(1/disp, min=1e-3, max=1e3) # 深度域(B*f=1)，相对深度截断，避免最小二乘时出现nan

        # 检查稀疏深度
        if sp.sum()==0.: # 稀疏深度中不存在可用值，直接输出相对深度
            pred = torch.clamp(rel, min=self.args.min_depth, max=self.args.max_depth) # 深度截断，[b,1,h,w]
            return {'pred': pred, 'pred_init': pred, 'rel': disp, 'pred_inter': None, 'guidance': None, 'confidence': None}

        # 最小二乘拟合
        with torch.no_grad():
            rel = self.lsf(rel, sp) if self.args.init_scailing else rel # [b,1,h,w]
            rel = torch.clamp(rel, min=self.args.min_depth, max=self.args.max_depth) # 深度截断

        if self.depth_norm:
            sp = sp/(self.dep_max+1e-6)
            rel = rel/(self.dep_max+1e-6)

        # 混合编码器
        c_sp_dyns = self.hy_encoder(img, sp) # [[b,32,h,w],[b,64,h,w],[b,128,h/2,w/2],[b,256,h/4,w/4],[b,256,h/8,w/8],[b,256,h/16,w/16]]

        # 解码器
        dc_sp_dyns = []
        c_sp = c_sp_dyns[-1] # [b,1024,h/16,w/16]
        for s, c_sp_dyn in enumerate(c_sp_dyns[1:5][::-1]): # resolution:1/8,1/4,1/2,1
            dc = resize(self.layerd[s](c_sp), c_sp_dyn) # up-scale
            c_sp = dc + c_sp_dyn
            dc_sp_dyns.append(c_sp)

        # 深度超分更新
        sp_projs = [] # resolution:1/8,1/4,1/2,1
        for k in [8, 4, 2]:
            sp_projs.append(F.max_pool2d(sp, kernel_size=k, stride=k, padding=0))
        sp_projs.append(sp)

        output = resize(ip, dc_sp_dyns[0]) # [b,1,h/8,w/8]
        for s, (dc_sp_dyn, sp_proj) in enumerate(zip(dc_sp_dyns, sp_projs)): # resolution:1/8,1/4,1/2,1
            c_proj = self.proj[s](dc_sp_dyn) # c=32

            sp_proj = resize(sp_proj, dc_sp_dyn) # align
            mask_ = torch.sum(sp_proj > 0.0, dim=1, keepdim=True)
            mask_ = (mask_ > 0.0).type_as(sp)

            output = resize(output, c_proj) # up-scale

            # 深度先验融合
            if s == 0: # 全局融合
                output = self.gat_refine(output, resize(rel, output))

            # 可变形空间传播
            weight, offset = self.weight_offset[s](output, c_proj) # c=9, c=18

            if self.args.preserve_input:
                output = (1.0 - mask_) * output + mask_ * sp_proj

            output = self.post_process(output.detach(), weight, offset) # c=1

            pred_inter.append(output)

        if self.depth_norm:
            pred_inter = [i*self.dep_max for i in pred_inter]

        if self.args.data_name == 'WaterScenes':
            if not self.training and self.args.preserve_input:
                pred_inter[-1] = (1.0 - mask) * pred_inter[-1] + mask * sp

        pred_inter = [torch.clamp(i, min=self.args.min_depth, max=self.args.max_depth) for i in pred_inter] # 深度截断

        # 深度图[b,1,h,w]，初始深度[b,1,h,w]，相对深度[b,1,h,w]，空间传播列表[b,1,h,w]*(次数+1)，亲和力[k^2,h,w]，置信图[b,1,h,w]
        return {'pred': pred_inter[-1], 'pred_init': ip, 'rel': rel, 'pred_inter': pred_inter, 'guidance': None, 'confidence': None}
