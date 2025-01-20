# Copyright (c) OpenMMLab. All rights reserved.
import copy

import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule

from mmpose.registry import MODELS
from .base_backbone import BaseBackbone
from .resnet import BasicBlock, ResLayer

import math
import torch
import torch.nn.functional as F
class my_parse(nn.Module):  
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2], repeat=1,
            block_cfg=None):  
        super().__init__()
        """
        GP divides the root into several nodes.
        The parameter `expend_w` controls the depth of the tree.
        The parameter `gp_list` specifies the number of nodes at each depth level.
        """
        self.per_and_com_list = nn.ModuleList([par_and_com(dim=dim, gp=gp, down_sample_rate=down_sample_rate,
                                                           expend_w=expend_w, gp_list=gp_list, block_cfg=block_cfg) for
                                               i in range(repeat)]) 
        self.Mlp = nn.ModuleList([Mlp(dim, dim * 4, dim) for j in range(repeat)])

    def forward(self, x):
        for i in range(len(self.per_and_com_list)):
            x = x + self.per_and_com_list[i](x.clone())
            _, _, h, w = x.shape
            x = x + self.Mlp[i](x.clone(), h, w)
        return x

class par_and_com(nn.Module):  
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2],
            block_cfg=None):  
        super().__init__()
        """
        The parameter `expend_w` controls the depth of the tree.
        The parameter `gp_list` specifies the number of nodes at each depth level.
        The parameter `gp` represents the number of child nodes.
        The parameter `dim` represents the number of feature channels.
        The parameter `down_sample_rate` specifies the downsampling rate of the feature map.
        """
        self.gp = gp  
        self.dim = dim 
        self.primi_dim = self.dim // self.gp  # Number of child node channels
        self.all_att = Attention(dim=self.dim,
                                 down_rate=down_sample_rate, num_heads=self.gp,
                                 block_cfg=block_cfg)  # Attention mechanism to obtain the contextual relationship between child nodes
        if expend_w <= 0:
            self.block = nn.ModuleList([nn.Identity() for i in range(gp)])
        else:
            self.block = nn.ModuleList([par_and_com(dim=self.primi_dim, gp=gp_list[expend_w - 1], expend_w=expend_w - 1,
                                                    gp_list=gp_list, down_sample_rate=down_sample_rate,
                                                    block_cfg=block_cfg) for i in range(gp)])
    def forward(self, x):  
        B, N, H, W = x.shape
        out_list = []
        pre_list = torch.chunk(x.clone(), self.gp, dim=1)  

        for i in range(self.gp):
            t = pre_list[i].clone()
            # t = self.stage[i]([t])[0]
            t = self.block[i](t.clone())
            out_list.append(t.clone())
        x_in = torch.cat(out_list, dim=1)  # B,N,H,W
        res = self.all_att(x_in) # context informaiton and self attention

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


class Attention(nn.Module):
    def __init__(
            self, dim, num_heads=1, qkv_bias=True, qk_scale=None,
            proj_drop=0.1, attn_head_dim=None, down_rate=0, mlp_radio=4, block_cfg=None):  
        super().__init__()
        self.mlp_hidden_dim = dim * mlp_radio
        self.dr = down_rate
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.dim = dim
        if down_rate != 0:
            self.down_sample = self._make_down_samples_branch(c_in=dim, c_out=dim,
                                                              down_mutile=int(math.log2(down_rate)))
        else:
            self.down_sample = nn.Identity()

        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads

        self.scale = qk_scale or head_dim ** -0.5
        self.norm1 = nn.LayerNorm(head_dim)
        self.mlp = Mlp(dim, dim * 4, dim)

    def _make_down_samples_branch(self, c_in=32, c_out=32, down_mutile=1):
        t = []
        for k in range(down_mutile):
            t.append(torch.nn.Conv2d(c_in, c_out,
                                     kernel_size=3, stride=2, padding=1, bias=False))
            t.append(torch.nn.BatchNorm2d(c_out))
            t.append(torch.nn.ReLU(inplace=True))

        return nn.Sequential(*t)

    def forward(self, x):  # B,C//gp,h,W
        B, C, H, W = x.shape
        x_down = self.down_sample(x)

        _, _, nh, nw = x_down.shape

        x = torch.chunk(x_down, self.num_heads, dim=1)  # B,c/n,nh,nw
        x = torch.cat(x, dim=2)  # B,c/n,Nnh,nw
        x = x.reshape(B, C // self.num_heads, -1)
        _, cn, _ = x.shape

        # -----------------------------attention begin--------------------------
        x = x.permute(0, 2, 1).contiguous()  # b NHW C
        x = self.norm1(x)
        _, N, _ = x.shape

        qkv = x.clone().unsqueeze(1)
        q, k, v = qkv.clone(), qkv.clone(), qkv.clone()  
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)  # B  Heads  NHW  C/Heads->B  Heads  C/Heads NHW ->B   NHW C
        # up sample
        x = x.permute(0, 2, 1).contiguous()  # B,c,n
        res = x.reshape(B, C, nh, nw)
        if self.dr != 0:
            res = F.interpolate(res, scale_factor=self.dr, mode='bilinear', align_corners=False)  
        res = self.mlp(res, H, W) 
        return res

class HourglassModule(BaseModule):
    """Hourglass Module for HourglassNet backbone.

    Generate module recursively and use BasicBlock as the base unit.

    Args:
        depth (int): Depth of current HourglassModule.
        stage_channels (list[int]): Feature channels of sub-modules in current
            and follow-up HourglassModule.
        stage_blocks (list[int]): Number of sub-modules stacked in current and
            follow-up HourglassModule.
        norm_cfg (dict): Dictionary to construct and config norm layer.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 depth,
                 stage_channels,
                 stage_blocks,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 init_cfg=None):
        # Protect mutable default arguments
        norm_cfg = copy.deepcopy(norm_cfg)
        super().__init__(init_cfg=init_cfg)

        self.depth = depth

        cur_block = stage_blocks[0]
        next_block = stage_blocks[1]

        cur_channel = stage_channels[0]
        next_channel = stage_channels[1]

        self.up1 = ResLayer(
            BasicBlock, cur_block, cur_channel, cur_channel, norm_cfg=norm_cfg)

        self.low1 = ResLayer(
            BasicBlock,
            cur_block,
            cur_channel,
            next_channel,
            stride=2,
            norm_cfg=norm_cfg)

        if self.depth > 1:
            self.low2 = HourglassModule(depth - 1, stage_channels[1:],
                                        stage_blocks[1:])
        else:
            self.low2 = ResLayer(
                BasicBlock,
                next_block,
                next_channel,
                next_channel,
                norm_cfg=norm_cfg)

        self.low3 = ResLayer(
            BasicBlock,
            cur_block,
            next_channel,
            cur_channel,
            norm_cfg=norm_cfg,
            downsample_first=False)

        self.up2 = nn.Upsample(scale_factor=2)

    def forward(self, x):
        """Model forward function."""
        up1 = self.up1(x)
        low1 = self.low1(x)
        low2 = self.low2(low1)
        low3 = self.low3(low2)
        up2 = self.up2(low3)
        return up1 + up2


@MODELS.register_module()
class HourglassNet(BaseBackbone):
    """HourglassNet backbone.

    Stacked Hourglass Networks for Human Pose Estimation.
    More details can be found in the `paper
    <https://arxiv.org/abs/1603.06937>`__ .

    Args:
        downsample_times (int): Downsample times in a HourglassModule.
        num_stacks (int): Number of HourglassModule modules stacked,
            1 for Hourglass-52, 2 for Hourglass-104.
        stage_channels (list[int]): Feature channel of each sub-module in a
            HourglassModule.
        stage_blocks (list[int]): Number of sub-modules stacked in a
            HourglassModule.
        feat_channel (int): Feature channel of conv after a HourglassModule.
        norm_cfg (dict): Dictionary to construct and config norm layer.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default:
            ``[
                dict(type='Normal', std=0.001, layer=['Conv2d']),
                dict(
                    type='Constant',
                    val=1,
                    layer=['_BatchNorm', 'GroupNorm'])
            ]``

    Example:
        >>> from mmpose.models import HourglassNet
        >>> import torch
        >>> self = HourglassNet()
        >>> self.eval()
        >>> inputs = torch.rand(1, 3, 511, 511)
        >>> level_outputs = self.forward(inputs)
        >>> for level_output in level_outputs:
        ...     print(tuple(level_output.shape))
        (1, 256, 128, 128)
        (1, 256, 128, 128)
    """

    def __init__(
        self,
        my_repeat=1,
        dr1=4,
        gp_list=[2],
        gp=2,
        dim=256,
        ew=1,
        downsample_times=5,
        num_stacks=2,
        stage_channels=(256, 256, 384, 384, 384, 512),
        stage_blocks=(2, 2, 2, 2, 2, 4),
        feat_channel=256,
        norm_cfg=dict(type='BN', requires_grad=True),
        init_cfg=[
            dict(type='Normal', std=0.001, layer=['Conv2d']),
            dict(type='Constant', val=1, layer=['_BatchNorm', 'GroupNorm'])
        ],
    ):
        # Protect mutable default arguments
        norm_cfg = copy.deepcopy(norm_cfg)
        super().__init__(init_cfg=init_cfg)

        self.num_stacks = num_stacks
        assert self.num_stacks >= 1
        assert len(stage_channels) == len(stage_blocks)
        assert len(stage_channels) > downsample_times

        cur_channel = stage_channels[0]

        self.stem = nn.Sequential(
            ConvModule(3, 128, 7, padding=3, stride=2, norm_cfg=norm_cfg),
            ResLayer(BasicBlock, 1, 128, 256, stride=2, norm_cfg=norm_cfg))

        self.hourglass_modules = nn.ModuleList([
            HourglassModule(downsample_times, stage_channels, stage_blocks)
            for _ in range(num_stacks)
        ])

        self.inters = ResLayer(
            BasicBlock,
            num_stacks - 1,
            cur_channel,
            cur_channel,
            norm_cfg=norm_cfg)

        self.conv1x1s = nn.ModuleList([
            ConvModule(
                cur_channel, cur_channel, 1, norm_cfg=norm_cfg, act_cfg=None)
            for _ in range(num_stacks - 1)
        ])

        self.out_convs = nn.ModuleList([
            ConvModule(
                cur_channel, feat_channel, 3, padding=1, norm_cfg=norm_cfg)
            for _ in range(num_stacks)
        ])

        self.remap_convs = nn.ModuleList([
            ConvModule(
                feat_channel, cur_channel, 1, norm_cfg=norm_cfg, act_cfg=None)
            for _ in range(num_stacks - 1)
        ])

        self.relu = nn.ReLU(inplace=True)

        # my_repeat = 1
        # ew = 1
        # dr1 = 4
        # dr2 = 4
        # dr3 = 2
        # dr4 = 0
        

        self.par1 = nn.ModuleList([my_parse(dim=dim, gp=gp, down_sample_rate=dr1, expend_w=ew, gp_list=gp_list,
                                          repeat=my_repeat,
                                          block_cfg=None) ]) 
     

    def forward(self, x):
        """Model forward function."""
        inter_feat = self.stem(x)#256 64 64
        out_feats = []

        for ind in range(self.num_stacks):
            single_hourglass = self.hourglass_modules[ind]
            out_conv = self.out_convs[ind]

            hourglass_feat = single_hourglass(inter_feat)#256 64 64
            out_feat = out_conv(hourglass_feat)# 256 64 64
            out_feat = self.par1[ind](out_feat)

            out_feats.append(out_feat)

            if ind < self.num_stacks - 1:
                inter_feat = self.conv1x1s[ind](
                    inter_feat) + self.remap_convs[ind](
                        out_feat)
                inter_feat = self.inters[ind](self.relu(inter_feat))

        return out_feats
