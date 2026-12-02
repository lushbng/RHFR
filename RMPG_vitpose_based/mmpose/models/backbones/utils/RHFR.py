# Copyright (c) OpenMMLab. All rights reserved.
import copy

import torch.nn as nn

import math
import torch
import torch.nn.functional as F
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


from fvcore.nn import FlopCountAnalysis, parameter_count

class RHFRBlock(nn.Module):

    def __init__(
        self,
        dim,
        gp=2,
        down_sample_rate=0,
        expend_w=2,
        gp_list=[2, 2],
        repeat=1,
        block_cfg=None,
        token_down_ratio=8,  # 新增：Token降维比例
        num_tokens=48*64,  # 新增：传入token数量N
        compress_ratio=1,


    ):
        super().__init__()

        self.token_down_ratio = token_down_ratio
        self.num_tokens = num_tokens
        self.M = num_tokens // token_down_ratio
        self.repeat = repeat
        # 创建token升降维层



        self.per_and_com_list = nn.ModuleList([
            par_and_com(
                dim=dim,
                gp=gp,
                down_sample_rate=down_sample_rate,
                expend_w=expend_w,
                gp_list=gp_list,
                block_cfg=block_cfg,
                repeat=repeat,
                source_dim=dim,
                compress_ratio=compress_ratio,
            )
            for _ in range(repeat)
        ])

        self.mlp = nn.ModuleList([
            Mlp_T(dim, dim * 4, dim)
            for _ in range(repeat)
        ])
        # self.mlp1 =  Mlp_T(dim, dim * 4, dim)

        self.norm1 = nn.ModuleList([
            nn.LayerNorm(dim)
            for _ in range(repeat)
        ])

        self.norm2 = nn.ModuleList([
            nn.LayerNorm(dim)
            for _ in range(repeat)
        ])

        self.dropout = nn.Dropout(0.)
    def forward(self, x):
        B, C, H, W = x.size()
        identity = x

        # 统一转为序列: [B, C, H, W] -> [B, N, C]  N=H*W
        x = x.reshape(B, C, -1).permute(0, 2, 1)

        for i in range(self.repeat):
            # 分支1：空间注意力模块
            x_norm = self.norm1[i](x)
            # 转回图像送入per_and_com，处理完再切回序列
            feat = x_norm.permute(0, 2, 1).reshape(B, C, H, W)
            feat = self.per_and_com_list[i](feat)
            feat = feat.reshape(B, C, -1).permute(0, 2, 1)
            x = x + self.dropout(feat)

            # 分支2：MLP
            x = x + self.dropout(self.mlp[i](self.norm2[i](x)))

        # 还原回图像特征 [B, N, C] -> [B, C, H, W]
        x = x.permute(0, 2, 1).reshape(B, C, H, W)
        return x
class par_and_com(nn.Module):

    def __init__(
        self,
        dim,
        gp=2,
        down_sample_rate=0,
        expend_w=2,
        gp_list=[2, 2],
        block_cfg=None,
        repeat=1,
        source_dim=1,
        compress_ratio=1,
    ):
        super().__init__()

        self.gp = gp
        self.dim = dim
        self.primi_dim = dim // gp

        self.all_att = Attention(
            dim=dim,
            down_rate=down_sample_rate,
            num_heads=gp,
            block_cfg=block_cfg,
            repeat=repeat,
            source_dim=source_dim,
            compress_ratio=compress_ratio,
        )

        if expend_w <= 0:

            self.block = nn.ModuleList([
                nn.Identity()
                for _ in range(gp)
            ])

        else:

            self.block = nn.ModuleList([
                par_and_com(
                    dim=self.primi_dim,
                    gp=gp_list[expend_w - 1],
                    expend_w=expend_w - 1,
                    gp_list=gp_list,
                    down_sample_rate=down_sample_rate,
                    block_cfg=block_cfg,
                    repeat=repeat,
                    source_dim=source_dim,
                    compress_ratio=compress_ratio,
                )
                for _ in range(gp)
            ])

    def forward(self, x,root=None):
        B, N, H, W = x.shape
        parts = torch.chunk(x.clone(), self.gp, dim=1)  # gp=parts
        outputs = [
            self.block[i](parts[i], root)
            if not isinstance(self.block[i], nn.Identity)
            else self.block[i](parts[i])
            for i in range(self.gp)
        ]

        x = torch.cat(outputs, dim=1)  # B,N,H,W


        return self.all_att(x,root)
class Attention(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=1,
        qkv_bias=True,
        qk_scale=None,
        proj_drop=0.,
        attn_head_dim=None,
        down_rate=0,
        block_cfg=None,
        repeat=1,
        source_dim=1,
        compress_ratio =1
    ):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads

        assert dim % num_heads == 0

        self.head_dim = dim // num_heads
 
        self.linear = nn.Linear(
            dim,
            dim
        )

        self.drop = nn.Dropout(
            proj_drop
        )
        # self.root_linear=nn.Linear(
        #     source_dim,
        #     dim,bias=False
        # )
        # self.norm=nn.LayerNorm(
        #     dim
        # )
                # 创建token升降维层
        self.compress_ratio = compress_ratio
        if self.compress_ratio!=1:
            self.token_down = nn.AvgPool2d(self.compress_ratio)  # or stride conv
            self.token_up = nn.Upsample(scale_factor=self.compress_ratio, mode='bilinear', align_corners=False)
        else:
            self.token_down=nn.Identity()
            self.token_up=nn.Identity()
        # self.sigmoid=nn.Sigmoid()
    def forward(self, x, root=None):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            x: [B, C, H, W]
        """

        B, C, H0, W0 = x.shape

        # -------------------------------------------------
        # Top-down decomposition
        # -------------------------------------------------
        x = self.token_down(x)

        B, C, H, W = x.shape
        N = H * W

        # -------------------------------------------------
        # [B,C,H,W] -> [B,N,C]
        # -------------------------------------------------
        x = x.flatten(2).transpose(1, 2)

        G = self.num_heads
        Cg = self.head_dim

        # -------------------------------------------------
        # Split into child nodes: [B,N,C] -> [B,N,G,Cg]
        # Each spatial position has G child nodes (heads)
        # -------------------------------------------------
        x = x.reshape(B, N, G, Cg)  # [B, N, G, Cg]

        # =================================================
        # Inter-node relation (Head-to-head attention)
        # Each token computes attention across G heads
        # =================================================
        # [B, N, G, Cg] @ [B, N, Cg, G] -> [B, N, G, G]
        relation = torch.matmul(
            x,
            x.transpose(-2, -1)
        )
        relation = relation / math.sqrt(Cg)
        relation = torch.softmax(relation, dim=-1)

        # [B, N, G, G] @ [B, N, G, Cg] -> [B, N, G, Cg]
        message = torch.matmul(
            relation,
            x
        )

        # =================================================
        # Root guidance (optional)
        # =================================================
        # if root is not None:
        #     root = self.token_down(root)
        #     root = root.flatten(2).transpose(1, 2)
        #     root = root.reshape(B, N, G, Cg)
        #     message = message + root

        # -------------------------------------------------
        # Merge child nodes: [B,N,G,Cg] -> [B,N,C]
        # -------------------------------------------------
        x = message.reshape(B, N, C)

        # -------------------------------------------------
        # Projection
        # -------------------------------------------------
        x = self.linear(x)
        x = self.drop(x)

        # -------------------------------------------------
        # Restore feature map: [B,N,C] -> [B,C,H,W]
        # -------------------------------------------------
        x = x.transpose(1, 2).reshape(B, C, H, W)

        # -------------------------------------------------
        # Bottom-up reconstruction
        # -------------------------------------------------
        x = self.token_up(x)

        return x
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
    gp=2
    ew=1
    G=[2]
    rmpg = RMPGBlock(dim=256, gp=gp, expend_w=ew, gp_list=G,
                                          repeat=1,
                                          block_cfg=None)
   

    if torch.cuda.is_available():
        rmpg = rmpg.cuda()
 

    
    # 打印模型摘要
    print("rmpg_channel \n:")
    print_model_summary(rmpg,input_size=(1, 64*48,256 )  )    

