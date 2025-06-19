# Copyright (c) OpenMMLab. All rights reserved.
import copy as cp
from collections import OrderedDict

import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, MaxPool2d
from mmengine.model import BaseModule
from mmengine.runner import load_state_dict

from mmpose.registry import MODELS
from mmpose.utils import get_root_logger
from .base_backbone import BaseBackbone
from .resnet import Bottleneck as _Bottleneck
from .utils import get_state_dict
import torch.nn.functional as F
import math
import torch
class RMPG(nn.Module):  # 仅对于一个特征图，只有纵向一次拓展，没有横向
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2], repeat=1,
            block_cfg=None):  # 这个gp是初始的,gp_list从第一次宽度拓展开始.如果ew=0,gl=[]则和基本block一样
        super().__init__()
        self.per_and_com_list = nn.ModuleList([par_and_com(dim=dim, gp=gp, down_sample_rate=down_sample_rate,
                                                           expend_w=expend_w, gp_list=gp_list, block_cfg=block_cfg) for
                                               i in range(repeat)])  # 有残差

        # block = blocks_dict[block_cfg['BLOCK']]
        # block_cfg['NUM_CHANNELS'] = [dim]
        # num_channels = block_cfg['NUM_CHANNELS']
        # block_cfg['NUM_BLOCKS'] = [1]
        # final_channels = [
        #     num_channels[i] * block.expansion for i in range(len(num_channels))
        # ]
        # self.neck = nn.ModuleList([self._make_stage(
        #     block_cfg, final_channels, multi_scale_output=False)[0] for j in range(repeat)])

        self.Mlp = nn.ModuleList([Mlp(dim, dim * 4, dim) for j in range(repeat)])

    def forward(self, x):
        for i in range(len(self.per_and_com_list)):
            x = x + self.per_and_com_list[i](x.clone())
            _, _, h, w = x.shape
            x = x + self.Mlp[i](x.clone(), h, w)
            # residual = x.clone()
            # x=self.conv_list[i](x)
            # x=self.relu(x+residual)
        return x

    def _make_stage(self, layer_config, num_inchannels, multi_scale_output=True):
        num_modules = layer_config['NUM_MODULES']
        num_branches = layer_config['NUM_BRANCHES']
        num_blocks = layer_config['NUM_BLOCKS']
        num_channels = layer_config['NUM_CHANNELS']
        block = blocks_dict[layer_config['BLOCK']]
        fuse_method = layer_config['FUSE_METHOD']

        modules = []
        for i in range(num_modules):
            # multi_scale_output is only used last module
            if not multi_scale_output and i == num_modules - 1:
                reset_multi_scale_output = False
            else:
                reset_multi_scale_output = True

            modules.append(
                HighResolutionModule(
                    num_branches,
                    block,
                    num_blocks,
                    num_inchannels,
                    num_channels,
                    fuse_method,
                    reset_multi_scale_output
                )
            )
            num_inchannels = modules[-1].get_num_inchannels()

        return nn.Sequential(*modules), num_inchannels


class par_and_com(nn.Module):  # 仅对于一个特征图，只有纵向一次拓展，没有横向
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2],
            block_cfg=None):  # 这个gp是初始的,gp_list从第一次宽度拓展开始.如果ew=0,gl=[]则和基本block一样
        super().__init__()
        '''
        gp 分裂个数
        dim 特征通道数 c_gp=dim//gp
        '''

        # 分裂
        self.gp = gp  # 分组数量
        self.dim = dim  # 整个特征图的通道
        self.primi_dim = self.dim // self.gp  # 分成基元后每个基元的通道

        # final
        # block = blocks_dict[block_cfg['BLOCK']]
        # block_cfg['NUM_CHANNELS'] = [self.dim]
        # num_channels = block_cfg['NUM_CHANNELS']
        # final_channels = [
        #     num_channels[i] * block.expansion for i in range(len(num_channels))
        # ]
        # self.neck, _ = self._make_stage(
        #     block_cfg, final_channels, multi_scale_output=False)

        # self.down = nn.ModuleList(
        #     [nn.Sequential(torch.nn.Conv2d(dim, self.primi_dim, kernel_size=3, stride=1, padding=1, bias=False),
        #                    torch.nn.BatchNorm2d(self.primi_dim),
        #                    torch.nn.ReLU(inplace=True)) for i in range(gp)])
        # 全局注意力
        self.all_att = Attention_R(dim=self.dim,
                                 down_rate=down_sample_rate, num_heads=self.gp,
                                 block_cfg=block_cfg)  # 有残差 如果计算量大可以先下采样,down_sample_rate下采样倍数

        if expend_w <= 0:
            self.block = nn.ModuleList([nn.Identity() for i in range(gp)])
        else:
            self.block = nn.ModuleList([par_and_com(dim=self.primi_dim, gp=gp_list[expend_w - 1], expend_w=expend_w - 1,
                                                    gp_list=gp_list, down_sample_rate=down_sample_rate,
                                                    block_cfg=block_cfg) for i in range(gp)])

        # 指导
        # self.guide_att=guide_att(dim=self.dim)

    def _make_stage(self, layer_config, num_inchannels, multi_scale_output=True):
        num_modules = layer_config['NUM_MODULES']
        num_branches = layer_config['NUM_BRANCHES']
        num_blocks = layer_config['NUM_BLOCKS']
        num_channels = layer_config['NUM_CHANNELS']
        block = blocks_dict[layer_config['BLOCK']]
        fuse_method = layer_config['FUSE_METHOD']

        modules = []
        for i in range(num_modules):
            # multi_scale_output is only used last module
            if not multi_scale_output and i == num_modules - 1:
                reset_multi_scale_output = False
            else:
                reset_multi_scale_output = True

            modules.append(
                HighResolutionModule(
                    num_branches,
                    block,
                    num_blocks,
                    num_inchannels,
                    num_channels,
                    fuse_method,
                    reset_multi_scale_output
                )
            )
            num_inchannels = modules[-1].get_num_inchannels()

        return nn.Sequential(*modules), num_inchannels

    def forward(self, x):  #
        B, N, H, W = x.shape
        out_list = []
        pre_list = torch.chunk(x.clone(), self.gp, dim=1)  # gp=parts

        for i in range(self.gp):
            t = pre_list[i].clone()
            # t = self.stage[i]([t])[0]
            t = self.block[i](t.clone())
            out_list.append(t.clone())
        x_in = torch.cat(out_list, dim=1)  # B,N,H,W
        res = self.all_att(x_in)  # 上下文关系，全局注意力

        return res


class Mlp(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            dw_act_layer=nn.GELU,
            drop=0.0,
            conv_cfg=None,
            norm_cfg=dict(type="BN", requires_grad=True),
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1, stride=1, padding=0, bias=True)

        self.act1 = nn.ReLU(inplace=True)
        self.norm1 = nn.BatchNorm2d(hidden_features)
        self.dw3x3 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,
                               groups=hidden_features, bias=True)

        self.act2 = nn.ReLU(inplace=True)
        self.norm2 = nn.BatchNorm2d(hidden_features)
        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=1, stride=1, padding=0, bias=True)

        self.act3 = nn.ReLU(inplace=True)
        self.norm3 = nn.BatchNorm2d(out_features)
        # self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x, H, W):
        if len(x.shape) == 3:
            B, N, C = x.shape
            if N == (H * W + 1):
                cls_tokens = x[:, 0, :]
                x_ = x[:, 1:, :].permute(0, 2, 1).contiguous().reshape(B, C, H, W)
            else:
                x_ = x.permute(0, 2, 1).contiguous().reshape(B, C, H, W)

            x_ = self.fc1(x_)
            x_ = self.norm1(x_)
            x_ = self.act1(x_)
            x_ = self.dw3x3(x_)
            x_ = self.norm2(x_)
            x_ = self.act2(x_)
            # x_ = self.drop(x_)
            x_ = self.fc2(x_)
            x_ = self.norm3(x_)
            x_ = self.act3(x_)
            # x_ = self.drop(x_)
            x_ = x_.reshape(B, C, -1).permute(0, 2, 1).contiguous()
            if N == (H * W + 1):
                x = torch.cat((cls_tokens.unsqueeze(1), x_), dim=1)
            else:
                x = x_
            return x

        elif len(x.shape) == 4:
            x = self.fc1(x)
            x = self.norm1(x)
            x = self.act1(x)
            x = self.dw3x3(x)
            x = self.norm2(x)
            x = self.act2(x)
            # x = self.drop(x)
            x = self.fc2(x)
            x = self.norm3(x)
            x = self.act3(x)
            # x = self.drop(x)
            return x

        else:
            raise RuntimeError("Unsupported input shape: {}".format(x.shape))


class Attention_R(nn.Module):
    def __init__(
            self, dim, num_heads=1, qkv_bias=True, qk_scale=None,
            proj_drop=0.1, attn_head_dim=None, down_rate=0, mlp_radio=4, block_cfg=None):  # 默认不进行下采样
        super().__init__()
        self.mlp_hidden_dim = dim * mlp_radio
        self.dr = down_rate
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.dim = dim
        # if down_rate != 0:
        #     self.down_sample = nn.ModuleList([self._make_down_samples_branch(c_in=head_dim, c_out=head_dim,
        #                                                                      down_mutile=int(math.log2(down_rate))) for
        #                                       i in range(num_heads)])
        # else:
        #     self.down_sample = nn.ModuleList([nn.Identity() for i in range(num_heads)])
        if down_rate != 0:
            self.down_sample = self._make_down_samples_branch(c_in=dim, c_out=dim,
                                                              down_mutile=int(math.log2(down_rate)))
        else:
            self.down_sample = nn.Identity()

        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads

        self.scale = qk_scale or head_dim ** -0.5

        # self.qkv = nn.Linear(dim, all_head_dim * 3, bias=qkv_bias)  # 这个还是有的
        self.norm1 = nn.LayerNorm(head_dim)
        # block = blocks_dict[block_cfg['BLOCK']]
        # block_cfg['NUM_CHANNELS'] = [self.dim]
        # num_channels = block_cfg['NUM_CHANNELS']
        # block_cfg['NUM_BLOCKS'] = [1]
        # final_channels = [
        #     num_channels[i] * block.expansion for i in range(len(num_channels))
        # ]
        # self.mlp, _ = self._make_stage(
        #     block_cfg, final_channels, multi_scale_output=False)
        self.mlp = Mlp(dim, dim * 4, dim)
        # self.multa_att=nn.MultiheadAttention(head_dim,num_heads=1,dropout=0.1,batch_first=True)

    def _make_stage(self, layer_config, num_inchannels, multi_scale_output=True):
        num_modules = layer_config['NUM_MODULES']
        num_branches = layer_config['NUM_BRANCHES']
        num_blocks = layer_config['NUM_BLOCKS']
        num_channels = layer_config['NUM_CHANNELS']
        block = blocks_dict[layer_config['BLOCK']]
        fuse_method = layer_config['FUSE_METHOD']

        modules = []
        for i in range(num_modules):
            # multi_scale_output is only used last module
            if not multi_scale_output and i == num_modules - 1:
                reset_multi_scale_output = False
            else:
                reset_multi_scale_output = True

            modules.append(
                HighResolutionModule(
                    num_branches,
                    block,
                    num_blocks,
                    num_inchannels,
                    num_channels,
                    fuse_method,
                    reset_multi_scale_output
                )
            )
            num_inchannels = modules[-1].get_num_inchannels()

        return nn.Sequential(*modules), num_inchannels

    def _make_down_samples_branch(self, c_in=32, c_out=32, down_mutile=1):
        t = []
        for k in range(down_mutile):
            t.append(torch.nn.Conv2d(c_in, c_out,
                                     kernel_size=3, stride=2, padding=1, bias=False))
            t.append(torch.nn.BatchNorm2d(c_out))
            t.append(torch.nn.ReLU(inplace=True))

        return nn.Sequential(*t)

    def forward(self, x):  # B,C//n,h,W
        B, C, H, W = x.shape
        x_down = self.down_sample(x)

        _, _, nh, nw = x_down.shape

        x = torch.chunk(x_down, self.num_heads, dim=1)  # B,c/n,nh,nw
        x = torch.cat(x, dim=2)  # B,c/n,Nnh,nw
        x = x.reshape(B, C // self.num_heads, -1)
        _, cn, _ = x.shape

        # -----------------------------attention begin--------------------------

        # print(nH_s,W_s)
        x = x.permute(0, 2, 1).contiguous()  # b NHW C

        x = self.norm1(x)
        _, N, _ = x.shape

        qkv = x.clone().unsqueeze(1)
        q, k, v = qkv.clone(), qkv.clone(), qkv.clone()  # make torchscript happy (cannot use tensor as tuple) B  Heads  NHW  C/Heads

        # attn = self.multa_att(qkv,qkv,qkv)#b,N,c
        # q = q * self.scale  # B  Heads  NHW  C/Heads
        attn = (q @ k.transpose(-2, -1))
        #
        attn = attn.softmax(dim=-1)
        # attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)  # B  Heads  NHW  C/Heads->B  Heads  C/Heads NHW ->B   NHW C

        # _------------------------------------attetion end self.attn(self.norm1(x))--------------
        # 上采样
        # x = self.norm2(x)
        x = x.permute(0, 2, 1).contiguous()  # B,c,n
        res = x.reshape(B, C, nh, nw)
        if self.dr != 0:
            res = F.interpolate(res, scale_factor=self.dr, mode='bilinear', align_corners=False)

        # x = x_in.clone() + x  # x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        res = self.mlp(res, H, W)  # x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        # x shape is (B_s,N,nH_sxW_s)
        # reshape

        return res


class Bottleneck(_Bottleneck):
    expansion = 4
    """Bottleneck block for MSPN.

    Args:
        in_channels (int): Input channels of this block.
        out_channels (int): Output channels of this block.
        stride (int): stride of the block. Default: 1
        downsample (nn.Module): downsample operation on identity branch.
            Default: None
        norm_cfg (dict): dictionary to construct and config norm layer.
            Default: dict(type='BN')
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__(in_channels, out_channels * 4, **kwargs)


class DownsampleModule(BaseModule):
    """Downsample module for MSPN.

    Args:
        block (nn.Module): Downsample block.
        num_blocks (list): Number of blocks in each downsample unit.
        num_units (int): Numbers of downsample units. Default: 4
        has_skip (bool): Have skip connections from prior upsample
            module or not. Default:False
        norm_cfg (dict): dictionary to construct and config norm layer.
            Default: dict(type='BN')
        in_channels (int): Number of channels of the input feature to
            downsample module. Default: 64
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 block,
                 num_blocks,
                 num_units=4,
                 has_skip=False,
                 norm_cfg=dict(type='BN'),
                 in_channels=64,
                 init_cfg=None):
        # Protect mutable default arguments
        norm_cfg = cp.deepcopy(norm_cfg)
        super().__init__(init_cfg=init_cfg)
        self.has_skip = has_skip
        self.in_channels = in_channels
        assert len(num_blocks) == num_units
        self.num_blocks = num_blocks
        self.num_units = num_units
        self.norm_cfg = norm_cfg
        self.layer1 = self._make_layer(block, in_channels, num_blocks[0])
        for i in range(1, num_units):
            module_name = f'layer{i + 1}'
            self.add_module(
                module_name,
                self._make_layer(
                    block, in_channels * pow(2, i), num_blocks[i], stride=2))

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = ConvModule(
                self.in_channels,
                out_channels * block.expansion,
                kernel_size=1,
                stride=stride,
                padding=0,
                norm_cfg=self.norm_cfg,
                act_cfg=None,
                inplace=True)

        units = list()
        units.append(
            block(
                self.in_channels,
                out_channels,
                stride=stride,
                downsample=downsample,
                norm_cfg=self.norm_cfg))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            units.append(block(self.in_channels, out_channels))

        return nn.Sequential(*units)

    def forward(self, x, skip1, skip2):
        out = list()
        for i in range(self.num_units):
            module_name = f'layer{i + 1}'
            module_i = getattr(self, module_name)
            x = module_i(x)
            if self.has_skip:
                x = x + skip1[i] + skip2[i]
            out.append(x)
        out.reverse()

        return tuple(out)


class UpsampleUnit(BaseModule):
    """Upsample unit for upsample module.

    Args:
        ind (int): Indicates whether to interpolate (>0) and whether to
           generate feature map for the next hourglass-like module.
        num_units (int): Number of units that form a upsample module. Along
            with ind and gen_cross_conv, nm_units is used to decide whether
            to generate feature map for the next hourglass-like module.
        in_channels (int): Channel number of the skip-in feature maps from
            the corresponding downsample unit.
        unit_channels (int): Channel number in this unit. Default:256.
        gen_skip: (bool): Whether or not to generate skips for the posterior
            downsample module. Default:False
        gen_cross_conv (bool): Whether to generate feature map for the next
            hourglass-like module. Default:False
        norm_cfg (dict): dictionary to construct and config norm layer.
            Default: dict(type='BN')
        out_channels (int): Number of channels of feature output by upsample
            module. Must equal to in_channels of downsample module. Default:64
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 ind,
                 num_units,
                 in_channels,
                 unit_channels=256,
                 gen_skip=False,
                 gen_cross_conv=False,
                 norm_cfg=dict(type='BN'),
                 out_channels=64,
                 init_cfg=None):
        # Protect mutable default arguments
        norm_cfg = cp.deepcopy(norm_cfg)
        super().__init__(init_cfg=init_cfg)
        self.num_units = num_units
        self.norm_cfg = norm_cfg
        self.in_skip = ConvModule(
            in_channels,
            unit_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm_cfg=self.norm_cfg,
            act_cfg=None,
            inplace=True)
        self.relu = nn.ReLU(inplace=True)

        self.ind = ind
        if self.ind > 0:
            self.up_conv = ConvModule(
                unit_channels,
                unit_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                norm_cfg=self.norm_cfg,
                act_cfg=None,
                inplace=True)

        self.gen_skip = gen_skip
        if self.gen_skip:
            self.out_skip1 = ConvModule(
                in_channels,
                in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                norm_cfg=self.norm_cfg,
                inplace=True)

            self.out_skip2 = ConvModule(
                unit_channels,
                in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                norm_cfg=self.norm_cfg,
                inplace=True)

        self.gen_cross_conv = gen_cross_conv
        if self.ind == num_units - 1 and self.gen_cross_conv:
            self.cross_conv = ConvModule(
                unit_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                norm_cfg=self.norm_cfg,
                inplace=True)

    def forward(self, x, up_x):
        out = self.in_skip(x)

        if self.ind > 0:
            up_x = F.interpolate(
                up_x,
                size=(x.size(2), x.size(3)),
                mode='bilinear',
                align_corners=True)
            up_x = self.up_conv(up_x)
            out = out + up_x
        out = self.relu(out)

        skip1 = None
        skip2 = None
        if self.gen_skip:
            skip1 = self.out_skip1(x)
            skip2 = self.out_skip2(out)

        cross_conv = None
        if self.ind == self.num_units - 1 and self.gen_cross_conv:
            cross_conv = self.cross_conv(out)

        return out, skip1, skip2, cross_conv


class UpsampleModule(BaseModule):
    """Upsample module for MSPN.

    Args:
        unit_channels (int): Channel number in the upsample units.
            Default:256.
        num_units (int): Numbers of upsample units. Default: 4
        gen_skip (bool): Whether to generate skip for posterior downsample
            module or not. Default:False
        gen_cross_conv (bool): Whether to generate feature map for the next
            hourglass-like module. Default:False
        norm_cfg (dict): dictionary to construct and config norm layer.
            Default: dict(type='BN')
        out_channels (int): Number of channels of feature output by upsample
            module. Must equal to in_channels of downsample module. Default:64
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 unit_channels=256,
                 num_units=4,
                 gen_skip=False,
                 gen_cross_conv=False,
                 norm_cfg=dict(type='BN'),
                 out_channels=64,
                 init_cfg=None):
        # Protect mutable default arguments
        norm_cfg = cp.deepcopy(norm_cfg)
        super().__init__(init_cfg=init_cfg)
        self.in_channels = list()
        for i in range(num_units):
            self.in_channels.append(Bottleneck.expansion * out_channels *
                                    pow(2, i))
        self.in_channels.reverse()
        self.num_units = num_units
        self.gen_skip = gen_skip
        self.gen_cross_conv = gen_cross_conv
        self.norm_cfg = norm_cfg
        for i in range(num_units):
            module_name = f'up{i + 1}'
            self.add_module(
                module_name,
                UpsampleUnit(
                    i,
                    self.num_units,
                    self.in_channels[i],
                    unit_channels,
                    self.gen_skip,
                    self.gen_cross_conv,
                    norm_cfg=self.norm_cfg,
                    out_channels=64))

    def forward(self, x):
        out = list()
        skip1 = list()
        skip2 = list()
        cross_conv = None
        for i in range(self.num_units):
            module_i = getattr(self, f'up{i + 1}')
            if i == 0:
                outi, skip1_i, skip2_i, _ = module_i(x[i], None)
            elif i == self.num_units - 1:
                outi, skip1_i, skip2_i, cross_conv = module_i(x[i], out[i - 1])
            else:
                outi, skip1_i, skip2_i, _ = module_i(x[i], out[i - 1])
            out.append(outi)
            skip1.append(skip1_i)
            skip2.append(skip2_i)
        skip1.reverse()
        skip2.reverse()

        return out, skip1, skip2, cross_conv


class SingleStageNetwork(BaseModule):
    """Single_stage Network.

    Args:
        unit_channels (int): Channel number in the upsample units. Default:256.
        num_units (int): Numbers of downsample/upsample units. Default: 4
        gen_skip (bool): Whether to generate skip for posterior downsample
            module or not. Default:False
        gen_cross_conv (bool): Whether to generate feature map for the next
            hourglass-like module. Default:False
        has_skip (bool): Have skip connections from prior upsample
            module or not. Default:False
        num_blocks (list): Number of blocks in each downsample unit.
            Default: [2, 2, 2, 2] Note: Make sure num_units==len(num_blocks)
        norm_cfg (dict): dictionary to construct and config norm layer.
            Default: dict(type='BN')
        in_channels (int): Number of channels of the feature from ResNetTop.
            Default: 64.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 has_skip=False,
                 gen_skip=False,
                 gen_cross_conv=False,
                 unit_channels=256,
                 num_units=4,
                 num_blocks=[2, 2, 2, 2],
                 norm_cfg=dict(type='BN'),
                 in_channels=64,
                 init_cfg=None):
        # Protect mutable default arguments
        norm_cfg = cp.deepcopy(norm_cfg)
        num_blocks = cp.deepcopy(num_blocks)
        super().__init__(init_cfg=init_cfg)
        assert len(num_blocks) == num_units
        self.has_skip = has_skip
        self.gen_skip = gen_skip
        self.gen_cross_conv = gen_cross_conv
        self.num_units = num_units
        self.unit_channels = unit_channels
        self.num_blocks = num_blocks
        self.norm_cfg = norm_cfg

        self.downsample = DownsampleModule(Bottleneck, num_blocks, num_units,
                                           has_skip, norm_cfg, in_channels)
        self.upsample = UpsampleModule(unit_channels, num_units, gen_skip,
                                       gen_cross_conv, norm_cfg, in_channels)

    def forward(self, x, skip1, skip2):
        mid = self.downsample(x, skip1, skip2)
        out, skip1, skip2, cross_conv = self.upsample(mid)

        return out, skip1, skip2, cross_conv


class ResNetTop(BaseModule):
    """ResNet top for MSPN.

    Args:
        norm_cfg (dict): dictionary to construct and config norm layer.
            Default: dict(type='BN')
        channels (int): Number of channels of the feature output by ResNetTop.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self, norm_cfg=dict(type='BN'), channels=64, init_cfg=None):
        # Protect mutable default arguments
        norm_cfg = cp.deepcopy(norm_cfg)
        super().__init__(init_cfg=init_cfg)
        self.top = nn.Sequential(
            ConvModule(
                3,
                channels,
                kernel_size=7,
                stride=2,
                padding=3,
                norm_cfg=norm_cfg,
                inplace=True), MaxPool2d(kernel_size=3, stride=2, padding=1))

    def forward(self, img):
        return self.top(img)


@MODELS.register_module()
class MSPN(BaseBackbone):
    """MSPN backbone. Paper ref: Li et al. "Rethinking on Multi-Stage Networks
    for Human Pose Estimation" (CVPR 2020).

    Args:
        unit_channels (int): Number of Channels in an upsample unit.
            Default: 256
        num_stages (int): Number of stages in a multi-stage MSPN. Default: 4
        num_units (int): Number of downsample/upsample units in a single-stage
            network. Default: 4
            Note: Make sure num_units == len(self.num_blocks)
        num_blocks (list): Number of bottlenecks in each
            downsample unit. Default: [2, 2, 2, 2]
        norm_cfg (dict): dictionary to construct and config norm layer.
            Default: dict(type='BN')
        res_top_channels (int): Number of channels of feature from ResNetTop.
            Default: 64.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default:
            ``[
                dict(type='Kaiming', layer=['Conv2d']),
                dict(
                    type='Constant',
                    val=1,
                    layer=['_BatchNorm', 'GroupNorm']),
                dict(
                    type='Normal',
                    std=0.01,
                    layer=['Linear']),
            ]``

    Example:
        >>> from mmpose.models import MSPN
        >>> import torch
        >>> self = MSPN(num_stages=2,num_units=2,num_blocks=[2,2])
        >>> self.eval()
        >>> inputs = torch.rand(1, 3, 511, 511)
        >>> level_outputs = self.forward(inputs)
        >>> for level_output in level_outputs:
        ...     for feature in level_output:
        ...         print(tuple(feature.shape))
        ...
        (1, 256, 64, 64)
        (1, 256, 128, 128)
        (1, 256, 64, 64)
        (1, 256, 128, 128)
    """

    def __init__(self,
                 unit_channels=256,
                 num_stages=4,
                 num_units=4,
                 num_blocks=[2, 2, 2, 2],
                 norm_cfg=dict(type='BN'),
                 res_top_channels=64,
                 init_cfg=[
                     dict(type='Kaiming', layer=['Conv2d']),
                     dict(
                         type='Constant',
                         val=1,
                         layer=['_BatchNorm', 'GroupNorm']),
                     dict(type='Normal', std=0.01, layer=['Linear']),
                 ]):
        # Protect mutable default arguments
        norm_cfg = cp.deepcopy(norm_cfg)
        num_blocks = cp.deepcopy(num_blocks)
        super().__init__(init_cfg=init_cfg)
        self.unit_channels = unit_channels
        self.num_stages = num_stages
        self.num_units = num_units
        self.num_blocks = num_blocks
        self.norm_cfg = norm_cfg

        assert self.num_stages > 0
        assert self.num_units > 1
        assert self.num_units == len(self.num_blocks)
        self.top = ResNetTop(norm_cfg=norm_cfg)
        self.multi_stage_mspn = nn.ModuleList([])
        for i in range(self.num_stages):
            if i == 0:
                has_skip = False
            else:
                has_skip = True
            if i != self.num_stages - 1:
                gen_skip = True
                gen_cross_conv = True
            else:
                gen_skip = False
                gen_cross_conv = False
            self.multi_stage_mspn.append(
                SingleStageNetwork(has_skip, gen_skip, gen_cross_conv,
                                   unit_channels, num_units, num_blocks,
                                   norm_cfg, res_top_channels))
        self.rmpg = RMPG(dim=64, gp=2, down_sample_rate=4, expend_w=1, gp_list=[2],
                                          repeat=1,
                                          block_cfg=None) 
    def forward(self, x):
        """Model forward function."""
        out_feats = []
        skip1 = None
        skip2 = None
        x = self.top(x)
        x=self.rmpg(x)
        for i in range(self.num_stages):
            out, skip1, skip2, x = self.multi_stage_mspn[i](x, skip1, skip2)
            out_feats.append(out)

        return out_feats

    def init_weights(self):
        """Initialize model weights."""
        if (isinstance(self.init_cfg, dict)
                and self.init_cfg['type'] == 'Pretrained'):
            logger = get_root_logger()
            state_dict_tmp = get_state_dict(self.init_cfg['checkpoint'])
            state_dict = OrderedDict()
            state_dict['top'] = OrderedDict()
            state_dict['bottlenecks'] = OrderedDict()
            for k, v in state_dict_tmp.items():
                if k.startswith('layer'):
                    if 'downsample.0' in k:
                        state_dict['bottlenecks'][k.replace(
                            'downsample.0', 'downsample.conv')] = v
                    elif 'downsample.1' in k:
                        state_dict['bottlenecks'][k.replace(
                            'downsample.1', 'downsample.bn')] = v
                    else:
                        state_dict['bottlenecks'][k] = v
                elif k.startswith('conv1'):
                    state_dict['top'][k.replace('conv1', 'top.0.conv')] = v
                elif k.startswith('bn1'):
                    state_dict['top'][k.replace('bn1', 'top.0.bn')] = v

            load_state_dict(
                self.top, state_dict['top'], strict=False, logger=logger)
            for i in range(self.num_stages):
                load_state_dict(
                    self.multi_stage_mspn[i].downsample,
                    state_dict['bottlenecks'],
                    strict=False,
                    logger=logger)
        else:
            super(MSPN, self).init_weights()
