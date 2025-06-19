# Copyright (c) OpenMMLab. All rights reserved.
import copy

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule

from mmpose.registry import MODELS
from .base_backbone import BaseBackbone
from .utils import channel_shuffle
import math
import torch.nn.functional as F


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

        self.Mlp = nn.ModuleList([Mlp_R(dim, dim * 4, dim) for j in range(repeat)])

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


class Mlp_R(nn.Module):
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
        self.mlp = Mlp_R(dim, dim * 4, dim)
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


class InvertedResidual(BaseModule):
    """InvertedResidual block for ShuffleNetV2 backbone.

    Args:
        in_channels (int): The input channels of the block.
        out_channels (int): The output channels of the block.
        stride (int): Stride of the 3x3 convolution layer. Default: 1
        conv_cfg (dict): Config dict for convolution layer.
            Default: None, which means using conv2d.
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='ReLU').
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed. Default: False.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 stride=1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 with_cp=False,
                 init_cfg=None):
        # Protect mutable default arguments
        norm_cfg = copy.deepcopy(norm_cfg)
        act_cfg = copy.deepcopy(act_cfg)
        super().__init__(init_cfg=init_cfg)
        self.stride = stride
        self.with_cp = with_cp

        branch_features = out_channels // 2
        if self.stride == 1:
            assert in_channels == branch_features * 2, (
                f'in_channels ({in_channels}) should equal to '
                f'branch_features * 2 ({branch_features * 2}) '
                'when stride is 1')

        if in_channels != branch_features * 2:
            assert self.stride != 1, (
                f'stride ({self.stride}) should not equal 1 when '
                f'in_channels != branch_features * 2')

        if self.stride > 1:
            self.branch1 = nn.Sequential(
                ConvModule(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    stride=self.stride,
                    padding=1,
                    groups=in_channels,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=None),
                ConvModule(
                    in_channels,
                    branch_features,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg),
            )

        self.branch2 = nn.Sequential(
            ConvModule(
                in_channels if (self.stride > 1) else branch_features,
                branch_features,
                kernel_size=1,
                stride=1,
                padding=0,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg),
            ConvModule(
                branch_features,
                branch_features,
                kernel_size=3,
                stride=self.stride,
                padding=1,
                groups=branch_features,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=None),
            ConvModule(
                branch_features,
                branch_features,
                kernel_size=1,
                stride=1,
                padding=0,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg))

    def forward(self, x):

        def _inner_forward(x):
            if self.stride > 1:
                out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
            else:
                x1, x2 = x.chunk(2, dim=1)
                out = torch.cat((x1, self.branch2(x2)), dim=1)

            out = channel_shuffle(out, 2)

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        return out


@MODELS.register_module()
class ShuffleNetV2(BaseBackbone):
    """ShuffleNetV2 backbone.

    Args:
        widen_factor (float): Width multiplier - adjusts the number of
            channels in each layer by this amount. Default: 1.0.
        out_indices (Sequence[int]): Output from which stages.
            Default: (0, 1, 2, 3).
        frozen_stages (int): Stages to be frozen (all param fixed).
            Default: -1, which means not freezing any parameters.
        conv_cfg (dict): Config dict for convolution layer.
            Default: None, which means using conv2d.
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='ReLU').
        norm_eval (bool): Whether to set norm layers to eval mode, namely,
            freeze running stats (mean and var). Note: Effect on Batch Norm
            and its variants only. Default: False.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed. Default: False.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default:
            ``[
                dict(type='Normal', std=0.01, layer=['Conv2d']),
                dict(
                    type='Constant',
                    val=1,
                    bias=0.0001
                    layer=['_BatchNorm', 'GroupNorm'])
            ]``
    """

    def __init__(self,
                 widen_factor=1.0,
                 out_indices=(3, ),
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 norm_eval=False,
                 with_cp=False,
                 init_cfg=[
                     dict(type='Normal', std=0.01, layer=['Conv2d']),
                     dict(
                         type='Constant',
                         val=1,
                         bias=0.0001,
                         layer=['_BatchNorm', 'GroupNorm'])
                 ]):
        # Protect mutable default arguments
        norm_cfg = copy.deepcopy(norm_cfg)
        act_cfg = copy.deepcopy(act_cfg)
        super().__init__(init_cfg=init_cfg)
        self.stage_blocks = [4, 8, 4]
        for index in out_indices:
            if index not in range(0, 4):
                raise ValueError('the item in out_indices must in '
                                 f'range(0, 4). But received {index}')

        if frozen_stages not in range(-1, 4):
            raise ValueError('frozen_stages must be in range(-1, 4). '
                             f'But received {frozen_stages}')
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.norm_eval = norm_eval
        self.with_cp = with_cp

        if widen_factor == 0.5:
            channels = [48, 96, 192, 1024]
        elif widen_factor == 1.0:
            channels = [116, 232, 464, 1024]
        elif widen_factor == 1.5:
            channels = [176, 352, 704, 1024]
        elif widen_factor == 2.0:
            channels = [244, 488, 976, 2048]
        else:
            raise ValueError('widen_factor must be in [0.5, 1.0, 1.5, 2.0]. '
                             f'But received {widen_factor}')

        self.in_channels = 24
        self.conv1 = ConvModule(
            in_channels=3,
            out_channels=self.in_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layers = nn.ModuleList()
        for i, num_blocks in enumerate(self.stage_blocks):
            layer = self._make_layer(channels[i], num_blocks)
            self.layers.append(layer)

        output_channels = channels[-1]
        self.layers.append(
            ConvModule(
                in_channels=self.in_channels,
                out_channels=output_channels,
                kernel_size=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg))
        
        self.rmpg = RMPG(dim=116, gp=2, down_sample_rate=4, expend_w=1, gp_list=[2],
                                          repeat=1,
                                          block_cfg=None) 
        # self.rmpg=nn.Identity()

    def _make_layer(self, out_channels, num_blocks):
        """Stack blocks to make a layer.

        Args:
            out_channels (int): out_channels of the block.
            num_blocks (int): number of blocks.
        """
        layers = []
        for i in range(num_blocks):
            stride = 2 if i == 0 else 1
            layers.append(
                InvertedResidual(
                    in_channels=self.in_channels,
                    out_channels=out_channels,
                    stride=stride,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                    with_cp=self.with_cp))
            self.in_channels = out_channels

        return nn.Sequential(*layers)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            for param in self.conv1.parameters():
                param.requires_grad = False

        for i in range(self.frozen_stages):
            m = self.layers[i]
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def init_weights(self):
        super(ShuffleNetV2, self).init_weights()

        if (isinstance(self.init_cfg, dict)
                and self.init_cfg['type'] == 'Pretrained'):
            return

        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d) and 'conv1' not in name:
                nn.init.normal_(m.weight, mean=0, std=1.0 / m.weight.shape[1])

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)

        outs = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.out_indices:
                
                outs.append(x)
                # print(x.size())
            if i==0:
                x=self.rmpg(x)

            # print(len(self.layers))
            # print(x.size())


        return tuple(outs)

    def train(self, mode=True):
        super().train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
