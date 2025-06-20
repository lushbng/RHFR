# Copyright (c) OpenMMLab. All rights reserved.
import copy

import torch.nn as nn

import math
import torch
import torch.nn.functional as F


class RMPGBlock(nn.Module):  # 仅对于一个特征图，只有纵向一次拓展，没有横向
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2], repeat=1,
            block_cfg=None):  # 这个gp是初始的,gp_list从第一次宽度拓展开始.如果ew=0,gl=[]则和基本block一样
        super().__init__()
        self.repeat=repeat
        self.per_and_com_list = nn.ModuleList([par_and_com(dim=dim, gp=gp, down_sample_rate=down_sample_rate,
                                                           expend_w=expend_w, gp_list=gp_list, block_cfg=block_cfg,repeat=repeat) for
                                               i in range(repeat)])  # 有残差
        if repeat<=1:
            self.Mlp = nn.ModuleList([Mlp_C(dim, dim * 4, dim) for j in range(repeat)])
        else:
            self.Mlp = nn.ModuleList([Mlp_T(dim, dim * 4, dim) for j in range(repeat)])
            self.dropout=nn.Dropout(0.1)
            self.ln=nn.ModuleList([nn.LayerNorm(dim) for _ in range(repeat)])
            self.ln1=nn.ModuleList([nn.LayerNorm(dim) for _ in range(repeat)])
    def forward(self, x):
        batch_size, channels, height, width = x.size()
        for i in range(len(self.per_and_com_list)):
            if  self.repeat<=1:
                x = x + self.per_and_com_list[i](x.clone())
                _, _, h, w = x.shape
                x = x + self.Mlp[i](x.clone(), h, w)
            else:
                x=x.view(batch_size,channels,-1).permute(0,2,1)
                x=self.ln[i](x)
                x = x + self.dropout(self.per_and_com_list[i](x.permute(0,2,1).view(batch_size, channels, height, width)).view(batch_size,channels,-1).permute(0,2,1))
                x = x + self.dropout(self.Mlp[i](self.ln1[i](x)))
                x=x.permute(0,2,1).view(batch_size, channels, height, width)
            # residual = x.clone()
            # x=self.conv_list[i](x)
            # x=self.relu(x+residual)
        return x


class par_and_com(nn.Module):  # 仅对于一个特征图，只有纵向一次拓展，没有横向
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2],
            block_cfg=None,repeat=1):  # 这个gp是初始的,gp_list从第一次宽度拓展开始.如果ew=0,gl=[]则和基本block一样
        super().__init__()
        '''
        gp 分裂个数
        dim 特征通道数 c_gp=dim//gp
        '''

        # 分裂
        self.gp = gp  # 分组数量
        self.dim = dim  # 整个特征图的通道
        self.primi_dim = self.dim // self.gp  # 分成基元后每个基元的通道
        # 全局注意力
        self.all_att = Attention(dim=self.dim,
                                 down_rate=down_sample_rate, num_heads=self.gp,
                                 block_cfg=block_cfg,repeat=repeat)  # 有残差 如果计算量大可以先下采样,down_sample_rate下采样倍数

        if expend_w <= 0:
            self.block = nn.ModuleList([nn.Identity() for i in range(gp)])
        else:
            self.block = nn.ModuleList([par_and_com(dim=self.primi_dim, gp=gp_list[expend_w - 1], expend_w=expend_w - 1,
                                                    gp_list=gp_list, down_sample_rate=down_sample_rate,
                                                    block_cfg=block_cfg,repeat=repeat) for i in range(gp)])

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

class Mlp_T(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Mlp_C(nn.Module):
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
            proj_drop=0.1, attn_head_dim=None, down_rate=0, mlp_radio=4, block_cfg=None,repeat=1):  # 默认不进行下采样
        super().__init__()
        self.repeat=repeat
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

        if repeat<=1:
            self.mlp = Mlp_C(dim, dim * 4, dim)
        else:
            self.linear=nn.Linear(dim,dim)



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
        # print(self.repeat)
        if self.repeat<=1:
            res = self.mlp(res, H, W)  
        else:
            res = self.linear(res.view(B,C,-1).permute(0,2,1)).permute(0,2,1).view(B,C,H,W)
        return res


class RMPGBlock_spi(nn.Module):  # 仅对于一个特征图，只有纵向一次拓展，没有横向
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2], repeat=1,
            block_cfg=None,num_heads=8,norm=False):  # 这个gp是初始的,gp_list从第一次宽度拓展开始.如果ew=0,gl=[]则和基本block一样
        super().__init__()
        self.par_and_com_spi = nn.ModuleList([par_and_com_spi(dim=dim, gp=gp, down_sample_rate=down_sample_rate,
                                                           expend_w=expend_w, gp_list=gp_list, block_cfg=block_cfg,num_heads=num_heads) for
                                               i in range(repeat)])  # 有残差

        self.Mlp = nn.ModuleList([Mlp_spi(dim, dim * 4, dim) for j in range(repeat)])
        self.repeat=repeat
        down_s = []
        self.down_rate=down_sample_rate
        if down_sample_rate!=0:
            for _ in range(int(math.log2(down_sample_rate))):
                down_s.extend([  torch.nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1, bias=False),torch.nn.BatchNorm2d(dim),torch.nn.ReLU(inplace=True)])
            self.down_s=nn.Sequential(*down_s)
        else:
            self.down_s=nn.Identity()
        # if repeat>1:
        self.norm=norm
        if norm==True:
            self.dropout=nn.Dropout(0)
            self.ln=nn.ModuleList([nn.Linear(dim,dim) for _ in range(repeat)])
            self.ln1=nn.ModuleList([nn.Linear(dim,dim) for _ in range(repeat)])
    def forward(self, x):
        x=self.down_s(x)
        B,C,H,W=x.size()
        x=x.reshape(B,C,-1).permute(0,2,1)

        for i in range(len(self.par_and_com_spi)):
            if self.norm==False:
                x = x+self.par_and_com_spi[i](x.clone())
                x = x+ self.Mlp[i](x.clone())
            else:
                x = x+self.dropout(self.par_and_com_spi[i](self.ln[i](x.clone())))
                x = x+ self.dropout(self.Mlp[i](self.ln1[i](x.clone())))
        x=x.permute(0,2,1).reshape(B,C,H,W)
        if self.down_rate!=0:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return x


class par_and_com_spi(nn.Module):  # 仅对于一个特征图，只有纵向一次拓展，没有横向
    def __init__(
            self, dim, gp=2, down_sample_rate=0, expend_w=2, gp_list=[2, 2],
            block_cfg=None,num_heads=8):  # 这个gp是初始的,gp_list从第一次宽度拓展开始.如果ew=0,gl=[]则和基本block一样
        super().__init__()
        '''
        gp 分裂个数
        dim 特征通道数 c_gp=dim//gp
        '''

        # 分裂
        self.gp = gp  # 分组数量
        self.dim = dim  # 整个特征图的通道
        self.primi_dim = self.dim // self.gp  # 分成基元后每个基元的通道


        # 全局注意力
        self.all_att = Attention_spi(dim=self.dim,num_heads=num_heads,qkv_bias=True)  # 有残差 如果计算量大可以先下采样,down_sample_rate下采样倍数

        self.norm=nn.LayerNorm(dim)

        if expend_w <= 0:
            self.block = nn.ModuleList([nn.Identity() for i in range(gp)])
        else:
            self.block = nn.ModuleList([par_and_com_spi(dim=self.dim, gp=gp_list[expend_w - 1], expend_w=expend_w - 1,
                                                    gp_list=gp_list, down_sample_rate=down_sample_rate,
                                                    block_cfg=block_cfg,num_heads=num_heads) for i in range(gp)])


    def forward(self, x):  #
        B, T, C = x.shape
        out_list = []
        pre_list = torch.chunk(x.clone(), self.gp, dim=1)  # gp=parts

        for i in range(self.gp):
            t = pre_list[i].clone()
            # t = self.stage[i]([t])[0]
            t = self.block[i](t.clone())
            out_list.append(t.clone())
        x_in = torch.cat(out_list, dim=1)  # B,T,C
        res = self.all_att(self.norm(x_in))  # 上下文关系，全局注意力

        return res




class Mlp_spi(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention_spi(nn.Module):
    def __init__(
            self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.,
            proj_drop=0., attn_head_dim=None,):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.dim = dim

        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads

        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

from fvcore.nn import FlopCountAnalysis, parameter_count
def print_model_summary(model, input_size=(1, 128, 48, 64)):
    """
    打印模型的参数量、计算量和显存占用（使用fvcore计算FLOPs）
    
    参数:
    model: PyTorch模型
    input_size: 输入张量的尺寸，默认为(1, 128, 48, 64)
    """
    def convert_bytes(bytes):
        if bytes < 1024:
            return f"{bytes} B"
        elif bytes < 1024 ** 2:
            return f"{bytes/1024:.5f} KB"
        elif bytes < 1024 ** 3:
            return f"{bytes/1024**2:.5f} MB"
        else:
            return f"{bytes/1024**3:.5f} GB"
    def convert_bytes1(bytes):
        # if bytes < 1024:
        #     return f"{bytes} B"
        # elif bytes < 1024 ** 2:
        #     return f"{bytes/1024:.2f} KB"
        # elif bytes < 1024 ** 3:
        #     return f"{bytes/1024**2:.2f} MB"
        # else:
            return f"{bytes/1024**3:.5f} GB"
    device = next(model.parameters()).device
    input_tensor = torch.randn(input_size).to(device)
    
    # 使用fvcore计算参数量和FLOPs
    params = parameter_count(model)
    flops = FlopCountAnalysis(model, input_tensor).total()
    
    # 计算显存占用
    torch.cuda.reset_peak_memory_stats()
    model.zero_grad()
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()
    peak_memory = torch.cuda.max_memory_allocated()
    
    # 打印结果
    print("="*50)
    print("模型分析结果（使用fvcore计算）")
    print("="*50)
    print(f"总参数量: {params['']:,} ({params['']/1e6:.5f} M)")
    print(f"可训练参数量: {params[''] - params.get('_non_trainable', 0):,} "
          f"({(params[''] - params.get('_non_trainable', 0))/1e6:.5f} M)")
    print(f"计算量 (FLOPs): {flops/1e9:.5f} GFLOPs")
    print(f"峰值显存占用: {convert_bytes1(peak_memory)}")
    print("="*50)
# 使用示例
if __name__ == "__main__":
    # 创建模型并移至GPU（如果可用）
    gp=4
    ew=1
    G=[4]
    rmpg_768 = RMPGBlock(dim=768, gp=2, down_sample_rate=4, expend_w=1, gp_list=[2],
                                          repeat=1,
                                          block_cfg=None)
    rmpg_256 = RMPGBlock(dim=256, gp=gp, down_sample_rate=4, expend_w=ew, gp_list=G,
                                          repeat=1,
                                          block_cfg=None)
    rmpg_spi_256 = RMPGBlock_spi(dim=256, gp=gp, down_sample_rate=2, expend_w=1, gp_list=[2],
                                          repeat=1,
                                    block_cfg=None)
    rmpg_spi_768 = RMPGBlock_spi(dim=768, gp=4, down_sample_rate=0, expend_w=1, gp_list=[4],
                                          repeat=1,
                                    block_cfg=None)


    if torch.cuda.is_available():
        rmpg_768 = rmpg_768.cuda()
        rmpg_256 = rmpg_256.cuda()

        rmpg_spi_768 = rmpg_spi_768.cuda()
        rmpg_spi_256 = rmpg_spi_256.cuda()

    
    # 打印模型摘要

    print("rmpg_channel  256\n:")
    print_model_summary(rmpg_256,input_size=(1, 256, 64,48)  )    
    print("rmpg_channel  768\n:")
    print_model_summary(rmpg_768,input_size=(1, 768, 16,12)  )    
    print("rmpg_spitial 256 \n:")
    print_model_summary(rmpg_spi_256,input_size=(1, 256, 64,48)  )    
    print("rmpg_spitial 768 \n:")
    print_model_summary(rmpg_spi_768,input_size=(1, 768, 16,12)  )    


    # print_model_summary(rmpg_spi,input_size=(1, 768, 16,12)  )    
