"""HMCFormer main SR architecture for BasicSR."""


import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_, LayerNorm2d
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from einops import rearrange, repeat
from basicsr.utils.registry import ARCH_REGISTRY


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def _norm(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return hidden_states * torch.rsqrt(variance + self.eps)

    def forward(self, hidden_states):
        return self.weight * self._norm(hidden_states.float()).type_as(hidden_states)


class DFE(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features
        self.conv = nn.Sequential(nn.Conv2d(in_features, in_features // 5, 1, 1, 0),
                        nn.LeakyReLU(negative_slope=0.2, inplace=True),
                        nn.Conv2d(in_features // 5, in_features // 5, 3, 1, 1),
                        nn.LeakyReLU(negative_slope=0.2, inplace=True),
                        nn.Conv2d(in_features // 5, out_features, 1, 1, 0))
        
        self.linear = nn.Conv2d(in_features, out_features,1,1,0)

    def forward(self, x, x_size):
        B, L, C = x.shape
        H, W = x_size
        x = x.permute(0, 2, 1).contiguous().view(B, C, H, W)
        x = self.conv(x) * self.linear(x)
        x = x.view(B, -1, H*W).permute(0,2,1).contiguous()
        return x


class Mlp(nn.Module):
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
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class dwconv(nn.Module):
    def __init__(self,hidden_features):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2, dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features
    def forward(self,x,x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class GateFFN(nn.Module): # SwiGLU
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.Sigmoid, drop=0.):
        super(GateFFN, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.prin = nn.Linear(in_features, hidden_features)
        self.up = nn.Linear(in_features, hidden_features)
        self.gate = dwconv(hidden_features)
        # self.dwconv = dwconv(hidden_features=hidden_features)
        self.out = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.act = act_layer()

    def forward(self, x, x_size):
        # x = self.prin(x)
        x = (self.act(self.gate(self.prin(x), x_size)) * self.up(x))
        # x = x + self.dwconv(x, x_size)
        x = self.out(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size[0], window_size[0], W // window_size[1], window_size[1], C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0], window_size[1], C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] * (window_size[0] * window_size[1]) / (H * W))
    x = windows.view(B, H // window_size[0], W // window_size[1], window_size[0], window_size[1], -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class DynamicPosBias(nn.Module):
    def __init__(self, dim, num_heads, residual):
        super().__init__()
        self.residual = residual
        self.num_heads = num_heads
        self.pos_dim = dim // 4
        self.pos_proj = nn.Linear(2, self.pos_dim)
        self.pos1 = nn.Sequential(
            RMSNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.pos_dim),
        )
        self.pos2 = nn.Sequential(
            RMSNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.pos_dim)
        )
        self.pos3 = nn.Sequential(
            RMSNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.num_heads)
        )
    def forward(self, biases):
        if self.residual:
            pos = self.pos_proj(biases) # 2Gh-1 * 2Gw-1, heads
            pos = pos + self.pos1(pos)
            pos = pos + self.pos2(pos)
            pos = self.pos3(pos)
        else:
            pos = self.pos3(self.pos2(self.pos1(self.pos_proj(biases))))
        return pos


class CFA(nn.Module):

    def __init__(
            self,
            dim,
            window_size=(8,8),
            num_heads=2,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=RMSNorm,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # self.scale = self.head_dim ** -0.5
        self.scale = dim // (2*num_heads)
        self.window_size = window_size

        self.kv = DFE(dim, dim*2) # DFE(dim, dim//2)
        self.q = DFE(dim, dim)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.permuted_window_size = (window_size[0], window_size[1]) # (window_size[0] // 2, window_size[1] // 2)
        aligned_relative_position_index = self.create_aligned_relative_position_index(self.permuted_window_size)
        self.register_buffer('aligned_relative_position_index', aligned_relative_position_index)
        
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.permuted_window_size[0] - 1) * 
                       (2 * self.permuted_window_size[1] - 1), num_heads))
        trunc_normal_(self.relative_position_bias_table, std=.02)

    # def create_aligned_relative_position_index(self, permuted_window_size):
    #     coords_h = torch.arange(permuted_window_size[0])
    #     coords_w = torch.arange(permuted_window_size[1])
    #     coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # 2, Wh, Ww
    #     coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
 
    #     relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
    #     relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2

    #     relative_coords[:, :, 0] += permuted_window_size[0] - 1  
    #     relative_coords[:, :, 1] += permuted_window_size[1] - 1  
        
    #     relative_coords[:, :, 0] *= 2 * permuted_window_size[1] - 1
    #     aligned_relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        
    #     aligned_relative_position_index = aligned_relative_position_index.reshape(
    #         permuted_window_size[0], permuted_window_size[1], 1, 1, 
    #         permuted_window_size[0] * permuted_window_size[1]
    #     ).repeat(1, 1, 2, 2, 1).permute(0, 2, 1, 3, 4).reshape(
    #         4 * permuted_window_size[0] * permuted_window_size[1],
    #         permuted_window_size[0] * permuted_window_size[1]
    #     )
    #     return aligned_relative_position_index

    def create_aligned_relative_position_index(self, window_size):
        Wh, Ww = window_size
        coords_h = torch.arange(Wh)
        coords_w = torch.arange(Ww)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # (2, Wh, Ww)
        coords_flatten = torch.flatten(coords, 1)  # (2, Wh*Ww)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, Wh*Ww, Wh*Ww)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (Wh*Ww, Wh*Ww, 2)
        relative_coords[:, :, 0] += Wh - 1
        relative_coords[:, :, 1] += Ww - 1
        relative_coords[:, :, 0] *= 2 * Ww - 1
        relative_position_index = relative_coords.sum(-1)  # (Wh*Ww, Wh*Ww)
        return relative_position_index

    def forward(self, x, y):

        B, H, W, C = x.shape
        # y = y.permute(0, 3, 1, 2)
        # y =  F.interpolate(y, (H, W), mode='bicubic', align_corners=False) # bchw
        # y = y.permute(0, 2, 3, 1)
        N = H*W 
        kv = self.kv(x.view(B, -1, C), (H, W)).view(B, H, W, 2*C)

        # window partition
        kv = window_partition(kv, self.window_size)
        kv = kv.view(-1, self.window_size[0]*self.window_size[1], C*2)

        # qv splitting
        xB, L, xC = kv.shape
        kv = kv.view(xB, L, self.num_heads, self.head_dim*2).permute(0, 2, 1, 3).contiguous()
        k, v = kv.chunk(2, dim=-1)
        # kv = kv.view(2, xB, self.num_heads, L//4, self.head_dim)
        # k, v = kv[0], kv[1] # B, num_heads, L, C//num_heads

        q = self.q(y.view(B, -1, C), (H, W)).view(B, H, W, C)
        q = window_partition(q, self.window_size)
        q = q.view(xB, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        q, k = self.q_norm(q), self.k_norm(k)

        # q = q * self.scale

        relative_position_bias = self.relative_position_bias_table[self.aligned_relative_position_index.view(-1)].view(self.window_size[0] * self.window_size[1],self.window_size[0] * self.window_size[1], -1)  # (L, L, num_heads)
        
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # (num_heads, L, L)
        
        attn = q @ k.transpose(-2, -1) / self.scale
        attn = attn + relative_position_bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).permute(0,2,1,3).contiguous().view(B, L, -1) 
        
        x = x.view(-1, self.window_size[0], self.window_size[1], C)
        x = window_reverse(x, (self.window_size[0],self.window_size[1]), H, W)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SCC(nn.Module):
    def __init__(self, dim, base_win_size, window_size, num_heads, value_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size 
        self.num_heads = num_heads

        self.qv = DFE(dim, dim)
        self.proj = nn.Linear(dim, dim)

        self.value_drop = nn.Dropout(value_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        min_h = min(self.window_size[0], base_win_size[0])
        min_w = min(self.window_size[1], base_win_size[1])
        self.base_win_size = (min_h, min_w)

        head_dim = dim // (2*num_heads)
        self.scale = head_dim
        self.spatial_linear = nn.Linear(self.window_size[0]*self.window_size[1] // (self.base_win_size[0]*self.base_win_size[1]), 1)

        self.H_sp, self.W_sp = self.window_size
        self.pos = DynamicPosBias(self.dim // 4, self.num_heads, residual=False)
    
    def spatial_linear_projection(self, x):
        B, num_h, L, C = x.shape
        H, W = self.window_size
        map_H, map_W = self.base_win_size

        x = x.view(B, num_h, map_H, H//map_H, map_W, W//map_W, C).permute(0,1,2,4,6,3,5).contiguous().view(B, num_h, map_H*map_W, C, -1)
        x = self.spatial_linear(x).view(B, num_h, map_H*map_W, C)
        return x
    
    def generate_relative_position_bias(self, x):
        position_bias_h = torch.arange(1 - self.window_size[0], self.window_size[0], device=x.device)
        position_bias_w = torch.arange(1 - self.window_size[1], self.window_size[1], device=x.device)
        biases = torch.stack(torch.meshgrid([position_bias_h, position_bias_w]))
        rpe_biases = biases.flatten(1).transpose(0, 1).contiguous().float()
        pos = self.pos(rpe_biases)

        coords_h = torch.arange(self.window_size[0], device=x.device)
        coords_w = torch.arange(self.window_size[1], device=x.device)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[0] - 1
        relative_position_index = relative_coords.sum(-1)

        relative_position_bias = pos[relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.base_win_size[0], self.window_size[0]//self.base_win_size[0], self.base_win_size[1], self.window_size[1]//self.base_win_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(0,1,3,5,2,4).contiguous().view(
            self.window_size[0] * self.window_size[1], self.base_win_size[0]*self.base_win_size[1], self.num_heads, -1).mean(-1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous() 
        return relative_position_bias

    def spatial_self_correlation(self, q, v):
        
        B, num_head, L, C = q.shape

        v = self.spatial_linear_projection(v) # [B, nh, Li, C]

        corr_map = (q @ v.transpose(-2,-1)) / self.scale # [B, nh, L, C] @ [B, nh, C, Li] = [B, nh, L, Li]
        relative_position_bias = self.generate_relative_position_bias(v)
        corr_map = corr_map + relative_position_bias.unsqueeze(0)

        # transformation
        v_drop = self.value_drop(v)
        x = (corr_map @ v_drop).permute(0,2,1,3).contiguous().view(B, L, -1) 

        return x
    
    def channel_self_correlation(self, q, v):
        
        B, num_head, L, C = q.shape

        # apply single head strategy
        q = q.permute(0,2,1,3).contiguous().view(B, L, num_head*C)
        v = v.permute(0,2,1,3).contiguous().view(B, L, num_head*C)

        # compute correlation map
        corr_map = (q.transpose(-2,-1) @ v) / L
        
        # transformation
        v_drop = self.value_drop(v)
        x = (corr_map @ v_drop.transpose(-2,-1)).permute(0,2,1).contiguous().view(B, L, -1)

        return x

    def forward(self, x):
        """
        Args:
            x: input features with shape of (B, H, W, C)
        """
        xB,xH,xW,xC = x.shape
        qv = self.qv(x.view(xB,-1,xC), (xH,xW)).view(xB, xH, xW, xC)

        # window partition
        qv = window_partition(qv, self.window_size)
        qv = qv.view(-1, self.window_size[0]*self.window_size[1], xC)

        # qv splitting
        B, L, C = qv.shape
        qv = qv.view(B, L, 2, self.num_heads, C // (2*self.num_heads)).permute(2,0,3,1,4).contiguous()
        q, v = qv[0], qv[1] # B, num_heads, L, C//num_heads

        # spatial self-correlation (S-SC)
        x_spatial = self.spatial_self_correlation(q, v)
        x_spatial = x_spatial.view(-1, self.window_size[0], self.window_size[1], C//2)
        x_spatial = window_reverse(x_spatial, (self.window_size[0],self.window_size[1]), xH, xW)  # xB xH xW xC

        # channel self-correlation (C-SC)
        x_channel = self.channel_self_correlation(q, v)
        x_channel = x_channel.view(-1, self.window_size[0], self.window_size[1], C//2)
        x_channel = window_reverse(x_channel, (self.window_size[0], self.window_size[1]), xH, xW) # xB xH xW xC

        # spatial-channel information fusion
        x = torch.cat([x_spatial, x_channel], -1)
        x = self.proj_drop(self.proj(x))

        return x # , x_spatial, x_channel


    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}'


class HierarchicalTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, base_win_size, window_size,
                 mlp_ratio=4., drop=0., value_drop=0., drop_path=0.,
                 act_layer=nn.SiLU, norm_layer=RMSNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size 
        self.mlp_ratio = mlp_ratio

        # check window size
        if (window_size[0] > base_win_size[0]) and (window_size[1] > base_win_size[1]):
            assert window_size[0] % base_win_size[0] == 0, "please ensure the window size is smaller than or divisible by the base window size"
            assert window_size[1] % base_win_size[1] == 0, "please ensure the window size is smaller than or divisible by the base window size"


        self.norm1 = norm_layer(dim)
        self.correlation = SCC(
            dim=dim, base_win_size=base_win_size, window_size=self.window_size, num_heads=num_heads,
            value_drop=value_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = GateFFN(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        # self.mlp = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        # self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def check_image_size(self, x, win_size):
        x = x.permute(0,3,1,2).contiguous()
        _, _, h, w = x.size()
        mod_pad_h = (win_size[0] - h % win_size[0]) % win_size[0]
        mod_pad_w = (win_size[1] - w % win_size[1]) % win_size[1]

        if mod_pad_h >= h or mod_pad_w >= w:
            pad_h, pad_w = h-1, w-1
            x = F.pad(x, (0, pad_w, 0, pad_h), 'reflect')
        else:
            pad_h, pad_w = 0, 0
        
        mod_pad_h = mod_pad_h - pad_h
        mod_pad_w = mod_pad_w - pad_w
        
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        x = x.permute(0,2,3,1).contiguous()
        return x

    def forward(self, x, x_size, win_size):
        H, W = x_size
        B, L, C = x.shape

        shortcut = x
        x = x.view(B, H, W, C)
        
        # padding
        x = self.check_image_size(x, win_size)
        _, H_pad, W_pad, _ = x.shape # shape after padding

        x = self.correlation(x) 

        # unpad
        x = x[:, :H, :W, :].contiguous()

        # norm
        x = x.view(B, H * W, C)
        x = self.norm1(x)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.norm2(self.mlp(x, x_size)))

        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"window_size={self.window_size}, mlp_ratio={self.mlp_ratio}"


class BasicLayer(nn.Module):

    def __init__(self, dim, input_resolution, depth, num_heads, base_win_size,
                 mlp_ratio=4., drop=0., value_drop=0.,drop_path=0., norm_layer=RMSNorm,
                   downsample=None, use_checkpoint=False, hier_win_ratios=[0.5,1,2,4,6,8]):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.win_hs = [int(base_win_size[0] * ratio) for ratio in hier_win_ratios]
        self.win_ws = [int(base_win_size[1] * ratio) for ratio in hier_win_ratios]

        # build blocks
        self.blocks = nn.ModuleList([
            HierarchicalTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, 
                                 base_win_size=base_win_size,
                                 window_size=(self.win_hs[i], self.win_ws[i]),
                                 mlp_ratio=mlp_ratio,
                                 drop=drop, value_drop=value_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):

        i = 0
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, x_size, (self.win_hs[i], self.win_ws[i]))
            else:
                x = blk(x, x_size, (self.win_hs[i], self.win_ws[i]))
            i = i + 1

        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"


class RHTB(nn.Module):

    def __init__(self, dim, input_resolution, depth, num_heads, base_win_size,
                 mlp_ratio=4., drop=0., value_drop=0., drop_path=0., norm_layer=RMSNorm, 
                 downsample=None, use_checkpoint=False, img_size=224, patch_size=4, 
                 resi_connection='1conv', hier_win_ratios=[0.5,1,2,4,6,8]):
        super(RHTB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(dim=dim,
                                         input_resolution=input_resolution,
                                         depth=depth,
                                         num_heads=num_heads,
                                         base_win_size=base_win_size,
                                         mlp_ratio=mlp_ratio,
                                         drop=drop, value_drop=value_drop,
                                         drop_path=drop_path,
                                         norm_layer=norm_layer,
                                         downsample=downsample,
                                         use_checkpoint=use_checkpoint,
                                         hier_win_ratios=hier_win_ratios)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                                      nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
            norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
            norm_layer=None)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x


class PatchEmbed(nn.Module):

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
            # self.norm = 1
        else:
            self.norm = None

    def forward(self, x, x_size):
        B, HW, C = x.shape
        if self.norm is not None:
            x = self.norm(x)
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])  # B Ph*Pw C
        return x


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. ' 'Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class UpsampleOneStep(nn.Sequential):
    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1)) 
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)


class ConvBlock(nn.Module):

    def __init__(self, dim,
                 drop_path=0.,
                 layer_scale=None,
                 kernel_size=3):
        super().__init__()

        self.conv1 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=1)
        self.norm1 = nn.BatchNorm2d(dim, eps=1e-5)
        
        self.act1 = nn.GELU(approximate='tanh')
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=1)
        self.norm2 = nn.BatchNorm2d(dim, eps=1e-5)
        self.layer_scale = layer_scale
        if layer_scale is not None and type(layer_scale) in [int, float]:
            self.gamma = nn.Parameter(layer_scale * torch.ones(dim))
            self.layer_scale = True
        else:
            self.layer_scale = False
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        if self.layer_scale:
            x = x * self.gamma.view(1, -1, 1, 1)
        x = input + self.drop_path(x)
        return x


class ConvBlockD(nn.Module):

    def __init__(self, dim_in,
                 dim_out,
                 drop_path=0.,
                 layer_scale=None,
                 kernel_size=1,
                 norm=True):
        super().__init__()
        self.norm = norm

        self.conv1 = nn.Conv2d(dim_in, dim_out, kernel_size=kernel_size, stride=1, padding=0)
        self.norm1 = nn.BatchNorm2d(dim_out, eps=1e-5)
        self.act1 = nn.GELU(approximate='tanh')
        self.conv2 = nn.Conv2d(dim_out, dim_out, kernel_size=kernel_size, stride=1, padding=0)
        self.norm2 = nn.BatchNorm2d(dim_out, eps=1e-5)
        self.layer_scale = layer_scale
        if layer_scale is not None and type(layer_scale) in [int, float]:
            self.gamma = nn.Parameter(layer_scale * torch.ones(dim_out))
            self.layer_scale = True
        else:
            self.layer_scale = False
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x

        if self.norm:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.act1(x)
            x = self.conv2(x)
            x = self.norm2(x)
        else:
            
            x = self.conv1(x)
            x = self.act1(x)
            x = self.conv2(x)
            
        if self.layer_scale:
            x = x * self.gamma.view(1, -1, 1, 1)
        # x = input + self.drop_path(x)
        return x


class MambaVisionMixer(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            conv_bias=True,
            bias=False,
            use_fast_path=True,
            layer_idx=None,
            device=None,
            dtype=None,
            reverse=False,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.reverse = reverse
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner // 2,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.conv1d_x = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias // 2,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )
        self.conv1d_z = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias // 2,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )

    def forward(self, hidden_states, ob_states):
    # def forward(self, hidden_states):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        b, h, w, d = hidden_states.shape
        # ob_states = ob_states.permute(0, 3, 1, 2)
        # ob_states = F.interpolate(y, (h, w), mode='bicubic', align_corners=False) # b, d, h, w
        # ob_states = ob_states.permute(0, 2, 3, 1)
        l = h*w
        # hidden_states = rearrange(hidden_states, "b h w d -> b (h w) d")
        hidden_states = hidden_states.view(b, -1, d)
        hidden_states = hidden_states + ob_states
        _, seqlen, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        # xz = rearrange(xz, "b l d -> b d l")
        xz = xz.permute(0, 2, 1).contiguous()
        x, z = xz.chunk(2, dim=1)
        dx = d // 2

        x, xr = x.chunk(2, dim=1)
        z, zr = z.chunk(2, dim=1)

        xr = torch.flip(xr, dims=[-1])
        zr = torch.flip(zr, dims=[-1])

        x = torch.concat([x, xr], dim=1)
        z = torch.concat([z, zr], dim=1)

        A = -torch.exp(self.A_log.float())
        x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same',
                            groups=self.d_inner // 2))
        z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same',
                            groups=self.d_inner // 2))
        x_dbl = x.permute(0, 2, 1).contiguous().view(-1, dx)
        x_dbl = self.x_proj(x_dbl)
        # x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt)
        _, d_dt = dt.shape
        dt = dt.view(b, l, d_dt).permute(0, 2, 1).contiguous()
        # dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
        B = B.view(b, l, self.d_state).permute(0, 2, 1).contiguous()
        # B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = C.view(b, l, self.d_state).permute(0, 2, 1).contiguous()
        # C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        y = selective_scan_fn(x.to('cuda'),
                              dt.to('cuda'),
                              A.to('cuda'),
                              B.to('cuda'),
                              C.to('cuda'),
                              self.D.float().to('cuda'),
                              z=None,
                              delta_bias=self.dt_proj.bias.float().to('cuda'),
                              delta_softplus=True,
                              return_last_state=None)
        
        y, yr = y.chunk(2, dim=1)
        z, zr = z.chunk(2, dim=1)

        # yr = torch.flip(yr, dims=[-1])
        # zr = torch.flip(zr, dims=[-1])

        yr = torch.flip(yr, dims=[-1])
        zr = torch.flip(zr, dims=[-1])

        y = torch.concat([y, yr], dim=1)
        z = torch.concat([z, zr], dim=1)

        z = z.to('cuda')
        y = torch.cat([y, z], dim=1)
        y = y.permute(0, 2, 1).contiguous()
        # y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)
        return out


class Block(nn.Module):
    def __init__(self,
                 dim,
                 window_size,
                 num_heads,
                 counter,
                 transformer_blocks,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=False,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.SiLU,
                 norm_layer=nn.LayerNorm,
                 Mlp_block=Mlp,
                 layer_scale=None,
                 reverse=False,
                 cra_window=8,
                 ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        if counter in transformer_blocks:
            self.is_cra = True
            self.cra_window = (cra_window, cra_window) if isinstance(cra_window, int) else tuple(cra_window)
            self.mixer = CFA(
                dim,
                window_size=self.cra_window,
                num_heads=num_heads)
            # self.mixer = Attention(
            #     dim,
            #     window_size,
            #     num_heads=num_heads,
            #     qkv_bias=qkv_bias,
            #     qk_norm=qk_scale,
            #     attn_drop=attn_drop,
            #     proj_drop=drop,
            #     norm_layer=norm_layer,
            # )
        else:
            self.is_cra = False
            self.cra_window = None
            self.mixer = MambaVisionMixer(d_model=dim,
                                          d_state=8,
                                          d_conv=3,
                                          expand=1,
                                          reverse=reverse,
                                          )
            # self.mixer = GatedDeltaNet(
            #     dim,
            #     num_heads=4,
            # )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = GateFFN(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        # self.mlp = Mlp_block(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        use_layer_scale = layer_scale is not None and type(layer_scale) in [int, float]
        self.gamma_1 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1
        self.gamma_2 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1

    def check_image_size(self, x, y, win_size):
        x = x.permute(0,3,1,2).contiguous()
        b, c, h, w = x.size()
        y = y.view(b, h, w, c).permute(0,3,1,2).contiguous()
        mod_pad_h = (win_size[0] - h % win_size[0]) % win_size[0]
        mod_pad_w = (win_size[1] - w % win_size[1]) % win_size[1]

        if mod_pad_h >= h or mod_pad_w >= w:
            pad_h, pad_w = h-1, w-1
            x = F.pad(x, (0, pad_w, 0, pad_h), 'reflect')
            y = F.pad(y, (0, pad_w, 0, pad_h), 'reflect')
        else:
            pad_h, pad_w = 0, 0
        
        mod_pad_h = mod_pad_h - pad_h
        mod_pad_w = mod_pad_w - pad_w
        
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        y = F.pad(y, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        x = x.permute(0,2,3,1).contiguous()
        y = y.permute(0,2,3,1).contiguous().view(b, -1, c)
        return x, y

    def forward(self, x, y, x_size, win_size):
        H, W = x_size
        B, L, C = x.shape

        shortcut = x
        x = x.view(B, H, W, C)
        
        # padding: keep LiM at the original block padding rule; only CrA follows the ablated CrA window.
        effective_win = self.cra_window if self.is_cra else win_size
        x, y = self.check_image_size(x, y, effective_win)
        _, H_pad, W_pad, _ = x.shape # shape after padding

        x = self.mixer(x, y) 
        x = x.view(B, H_pad, W_pad, C)

        # unpad
        x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        x = self.norm1(x)

        # norm
        # x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.norm2(self.mlp(x, x_size)))

        return x


class MambaVisionLayer(nn.Module):
    """
    MambaVision layer"
    """

    def __init__(self,
                 dim,
                 depth,
                 num_heads,
                 window_size,
                 conv=False,
                 downsample=None,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 layer_scale=None,
                 layer_scale_conv=None,
                 transformer_blocks=[],
                 reverse=False,
                 cra_window=8,
                 ):
        """
        Args:
            dim: feature size dimension.
            depth: number of layers in each stage.
            window_size: window size in each stage.
            conv: bool argument for conv stage flag.
            downsample: bool argument for down-sampling.
            mlp_ratio: MLP ratio.
            num_heads: number of heads in each stage.
            qkv_bias: bool argument for query, key, value learnable bias.
            qk_scale: bool argument to scaling query, key.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            drop_path: drop path rate.
            norm_layer: normalization layer.
            layer_scale: layer scaling coefficient.
            layer_scale_conv: conv layer scaling coefficient.
            transformer_blocks: list of transformer blocks.
        """

        super().__init__()
        self.conv = conv
        self.transformer_block = False
        if conv:
            self.blocks = nn.ModuleList([ConvBlock(dim=dim,
                                                   drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                                   layer_scale=layer_scale_conv)
                                         for i in range(depth)])
            self.transformer_block = False
        else:
            self.blocks = nn.ModuleList([Block(dim=dim,
                                               window_size=window_size,
                                               counter=i,
                                               transformer_blocks=transformer_blocks,
                                               num_heads=num_heads,
                                               mlp_ratio=mlp_ratio,
                                               qkv_bias=qkv_bias,
                                               qk_scale=qk_scale,
                                               drop=drop,
                                               attn_drop=attn_drop,
                                               drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                               layer_scale=layer_scale,
                                               reverse=reverse,
                                               cra_window=cra_window,)
                                         for i in range(depth)])
            self.transformer_block = True

        self.downsample = None
        self.do_gt = False
        self.window_size = window_size

    def forward(self, x, y, x_size):
        # _, _, H, W = x.shape

        for _, blk in enumerate(self.blocks):
            x = blk(x, y, x_size, (self.window_size, self.window_size))
        if self.downsample is None:
            return x
        else:
            return self.downsample(x)


class MambaVision(nn.Module):

    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 dim=80,
                 in_dim=32,
                 depths=4,
                 window_size=[8,8],
                 mlp_ratio=2,
                 num_heads=2,
                 drop_path_rate=0.,
                 in_chans=3,
                 num_classes=1000,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 layer_scale=None,
                 layer_scale_conv=None,
                 reverse=False,
                 cra_window=8,
                 **kwargs):
        super().__init__()
        num_features = dim
        self.num_classes = num_classes
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
            norm_layer=None)
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
            norm_layer=None)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]
        conv = False
        self.level = MambaVisionLayer(dim=dim,
                                      depth=depths,
                                      num_heads=num_heads,
                                      window_size=window_size,
                                      mlp_ratio=mlp_ratio,
                                      qkv_bias=qkv_bias,
                                      qk_scale=qk_scale,
                                      conv=conv,
                                      drop=drop_rate,
                                      attn_drop=attn_drop_rate,
                                      drop_path=dpr,
                                      downsample=None,
                                      layer_scale=layer_scale,
                                      layer_scale_conv=layer_scale_conv,
                                      # transformer_blocks=list(range(depths // 2 + 1, depths)) if depths % 2 != 0 else list(range(depths // 2, depths)),
                                      transformer_blocks=[i for i in range(depths) if i % 2 == 1],
                                      reverse=reverse,
                                      cra_window=cra_window,)
        self.norm = nn.BatchNorm2d(num_features)
        self.conv = nn.Conv2d(num_features, num_features, 3, 1, 1)
        # self.norm = RMSNorm(num_features)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(num_features, num_classes) if num_classes > 0 else nn.Identity()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, LayerNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'rpb'}

    def forward_features(self, x, y, x_size):
        x = self.patch_embed(self.conv(self.patch_unembed(self.level(x, y, x_size), x_size))) + x
        # x = self.patch_embed(x)
        # x = self.level(x, x_size)
        # x = self.norm(x)
        # x = self.patch_unembed(x)
        return x

    def forward(self, x, y, x_size):
        x = self.forward_features(x, y, x_size)
        return x


class HMVT(nn.Module):

    def __init__(self, img_size=64, patch_size=1, in_chans=3,
                 embed_dim=36, upper_dim=28, hidden_dim=18, depths=[6, 6, 6, 6], num_heads=[6, 6, 6, 6],
                 base_win_size=[8, 8], mlp_ratio=1.5,
                 drop_rate=0., value_drop_rate=0., drop_path_rate=0.,
                 norm_layer=RMSNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, upscale=2, img_range=1., upsampler='pixelshuffledirect', resi_connection='1conv',
                 hier_win_ratios=[0.5,1,2,4,6,8], #train_phase=True,
                 **kwargs):
        super(HMVT, self).__init__()
        # self.train_phase = train_phase
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.base_win_size = base_win_size

        #####################################################################################################
        ################################### 1, shallow feature extraction ###################################
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim+upper_dim, 3, 1, 1)

        #####################################################################################################
        ################################### 2, deep feature extraction ######################################
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.upper_dim = upper_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_embed_1 = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_embed_2 = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_embed_3 = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_embed_4 = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        
        self.hr_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.hr_embed_1 = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=48, embed_dim=48,
            norm_layer=norm_layer if self.patch_norm else None)
        self.hr_embed_2 = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=36, embed_dim=36,
            norm_layer=norm_layer if self.patch_norm else None)
        self.hr_embed_3 = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=48, embed_dim=48,
            norm_layer=norm_layer if self.patch_norm else None)
        # self.hr_embed_4 = PatchEmbed(
        #     img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
        #     norm_layer=norm_layer if self.patch_norm else None)
        
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution


        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_unembed_1 = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=48, embed_dim=48,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_unembed_2 = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=36, embed_dim=36,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_unembed_3 = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=48, embed_dim=48,
            norm_layer=norm_layer if self.patch_norm else None)
        self.patch_unembed_4 = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        
        self.hr_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.hr_unembed_1 = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.hr_unembed_2 = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.hr_unembed_3 = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        # self.hr_unembed_4 = PatchUnEmbed(
        #     img_size=img_size, patch_size=patch_size, in_chans=upper_dim, embed_dim=upper_dim,
        #     norm_layer=norm_layer if self.patch_norm else None)

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 

        # build Residual Hierarchical Transformer blocks (RHTB)
        hit_dim = [embed_dim, 48, 36, 48]
        
        self.hit_layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = RHTB(dim=hit_dim[i_layer],
                         input_resolution=(patches_resolution[0],
                                           patches_resolution[1]),
                         depth=depths[i_layer],
                         num_heads=num_heads[i_layer],
                         base_win_size=base_win_size,
                         mlp_ratio=self.mlp_ratio,
                         drop=drop_rate, value_drop=value_drop_rate,
                         drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],  # no impact on SR results
                         norm_layer=norm_layer,
                         downsample=None,
                         use_checkpoint=use_checkpoint,
                         img_size=img_size,
                         patch_size=patch_size,
                         resi_connection=resi_connection,
                         hier_win_ratios=hier_win_ratios
                         )
            self.hit_layers.append(layer)

        self.mv_layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = MambaVision(dim=upper_dim,
                                in_dim=12,
                                depths=6,
                                window_size=8,
                                mlp_ratio=self.mlp_ratio,
                                num_heads=2,
                                drop_path_rate=0.,
                                in_chans=upper_dim,
                                conv=False,
                                reverse=False
                                )
            self.mv_layers.append(layer)

        self.chsc_1 = nn.Linear(embed_dim, 48)
        self.chsc_2 = nn.Linear(48, 36)
        self.chsc_3 = nn.Linear(36, 48)
        self.chsc_4 = nn.Linear(48, embed_dim)

        self.adp_1 = ConvBlockD(48, upper_dim, kernel_size=1, norm=False)
        self.adp_2 = ConvBlockD(36, upper_dim, kernel_size=1, norm=False)
        self.adp_3 = ConvBlockD(48, upper_dim, kernel_size=1, norm=False)
        self.adp_4 = ConvBlockD(embed_dim, upper_dim, kernel_size=1, norm=False)
        # self.adp_5 = ConvBlockD(embed_dim, upper_dim, kernel_size=1, norm=False)

        self.adu_1 = ConvBlockD(upper_dim, 48, kernel_size=1, norm=False) #Mlp(embed_dim+upper_dim, embed_dim, embed_dim)
        self.adu_2 = ConvBlockD(upper_dim, 36, kernel_size=1, norm=False) #Mlp(embed_dim+upper_dim, embed_dim, embed_dim)
        self.adu_3 = ConvBlockD(upper_dim, 48, kernel_size=1, norm=False) #Mlp(embed_dim+upper_dim, embed_dim, embed_dim)
        # self.adu_4 = ConvBlockD(upper_dim, embed_dim, kernel_size=1, norm=False) #Mlp(embed_dim+upper_dim, embed_dim, embed_dim)
        # self.adu_4 = Mlp(embed_dim+upper_dim, embed_dim, embed_dim)


        # build the last conv layer in deep feature extraction
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        #####################################################################################################
        ################################ 3, high quality image reconstruction ################################
        if self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                      nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim+upper_dim, num_out_ch,
                                            (patches_resolution[0], patches_resolution[1]))
        elif self.upsampler == 'nearest+conv':
            # for real-world SR (less artifacts)
            assert self.upscale == 4, 'only support x4 now.'
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                      nn.LeakyReLU(inplace=True))
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            # for image denoising and JPEG compression artifact reduction
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)
        
        # self.ref = nn.Conv2d(12, 12, 3, 1, 1)
        # self.fusion = nn.Conv2d(12, num_out_ch, 3, 1, 1)

        self.ref = nn.Conv2d(upper_dim, upper_dim, 3, 1, 1)
        # self.fusion = UpsampleOneStep(upscale, upper_dim, num_out_ch, (patches_resolution[0], patches_resolution[1]))
        # self.fuse = nn.Conv2d(embed_dim+upper_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}


    def forward_features(self, x, y):
        x_size = (x.shape[2], x.shape[3])
        # y_size = (x.shape[2]*self.upscale, x.shape[3]*self.upscale)
        y_size = (y.shape[2], y.shape[3])

        H = x.shape[2] *self.upscale
        W = x.shape[3] *self.upscale
        h = x.shape[2]
        w = x.shape[3]

        x = self.patch_embed(x)
        y = self.hr_embed(y)

        if self.ape:
            x = x + self.absolute_pos_embed
            y = y + self.absolute_pos_embed
        x = self.pos_drop(x)
        y = self.pos_drop(y)


        num_layers = len(self.hit_layers)

        for idx in range(num_layers):
            # -------------------------------------------------
            # 0) 取出本层各个模块
            # -------------------------------------------------
            hit             = self.hit_layers[idx]
            chsc            = getattr(self, f"chsc_{idx+1}")
            patch_unembed   = getattr(self, f"patch_unembed_{idx+1}")
            adp             = getattr(self, f"adp_{idx+1}")
            patch_embed     = getattr(self, f"patch_embed_{idx+1}")
            mv              = self.mv_layers[idx]

            # 高分辨率支路——最后一层可能不存在
            hr_unembed = getattr(self, f"hr_unembed_{idx+1}", None)
            adu        = getattr(self, f"adu_{idx+1}",        None)
            hr_embed   = getattr(self, f"hr_embed_{idx+1}",   None)

            # -------------------------------------------------
            # 1) 低分辨率 (x) 分支
            # -------------------------------------------------
            x = hit(x if idx == 0 else x + ys, x_size)
            x = chsc(x)

            xu = patch_unembed(x, x_size)
            # xu = F.interpolate(xu, (H, W), mode='bicubic', align_corners=False)
            xu = adp(xu)
            xu = patch_embed(xu)

            # -------------------------------------------------
            # 2) 高分辨率 (y) 分支
            # -------------------------------------------------
            y = mv(y, xu, y_size)

            # 只有前三层有 ys → 再馈给下一层
            if hr_unembed is not None:
                ys = hr_unembed(y, y_size)
                # ys = F.interpolate(ys, (h, w), mode='bicubic', align_corners=False)
                ys = adu(ys)
                ys = hr_embed(ys)
            else:
                # 第 4 层没有 ys，循环就此结束
                ys = None


        # count = 1
        # # for hit_layer, mv_layer in zip(self.hit_layers, self.mv_layers):

        #     # if count == 1:
        # x = self.hit_layers[0](x, x_size)
        # x = self.chsc_1(x)
        # xu = self.patch_unembed_1(x, x_size) # 48, 48
        # # xu = F.interpolate(xu, (H, W), mode='bicubic', align_corners=False)
        # xu = self.adp_1(xu)
        # xu = self.patch_embed_1(xu)

        # y = self.mv_layers[0](y, xu, y_size)
        # ys = self.hr_unembed_1(y, y_size)                
        # # ys = F.interpolate(ys, (h, w), mode='bicubic', align_corners=False)
        # ys = self.adu_1(ys) # 12, 48
        # ys = self.hr_embed_1(ys) # 48, 48
        #         # xy = self.adu_1(torch.concat([x, ys], dim=-1))

        #         # count = count + 1
        #     # elif count == 2:
        # x = self.hit_layers[1](x+ys, x_size)
        # x = self.chsc_2(x)
        # xu = self.patch_unembed_2(x, x_size)
        # # xu = F.interpolate(xu, (H, W), mode='bicubic', align_corners=False)
        # xu = self.adp_2(xu)
        # xu = self.patch_embed_2(xu)

        # y = self.mv_layers[1](y, xu, y_size)
        # ys = self.hr_unembed_2(y, y_size)
        #         # ys = F.adaptive_avg_pool2d(ys, (h, w)) + F.adaptive_max_pool2d(ys, (h, w))                
        # # ys = F.interpolate(ys, (h, w), mode='bicubic', align_corners=False)
        # ys = self.adu_2(ys)
        # ys = self.hr_embed_2(ys)
        #         # xy = self.adu_2(torch.concat([x, ys], dim=-1))

        #         # count = count + 1
        #     # elif count == 3:
        # x = self.hit_layers[2](x+ys, x_size)
        # x = self.chsc_3(x)
        # xu = self.patch_unembed_3(x, x_size)
        # # xu = F.interpolate(xu, (H, W), mode='bicubic', align_corners=False)
        # xu = self.adp_3(xu)
        # xu = self.patch_embed_3(xu)

        # y = self.mv_layers[2](y, xu, y_size)
        # ys = self.hr_unembed_3(y, y_size)                
        # # ys = F.interpolate(ys, (h, w), mode='bicubic', align_corners=False)
        # ys = self.adu_3(ys)
        # ys = self.hr_embed_3(ys)
        #         # xy = self.adu_3(torch.concat([x, ys], dim=-1))

        #         # count = count + 1
        #     # elif count == 4:
        # x = self.hit_layers[3](x+ys, x_size)
        # x = self.chsc_4(x)
        # xu = self.patch_unembed_4(x, x_size)
        # # xu = F.interpolate(xu, (H, W), mode='bicubic', align_corners=False)
        # xu = self.adp_4(xu)
        # xu = self.patch_embed_4(xu)

        # y = self.mv_layers[3](y, xu, y_size)

        ######
        # ys = self.hr_unembed_4(y, y_size)                
        # ys = F.interpolate(ys, (h, w), mode='bicubic', align_corners=False)
        # ys = self.adu_4(ys)
        # ys = self.hr_embed_4(ys)
                # count = count + 1
            
        # x = self.hit_layers[4](x+ys, x_size)

        x = self.patch_unembed(x, x_size)
        y = self.hr_unembed(y, y_size)
        return x, y

    def forward(self, x):
        _, _, H, W = x.shape

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range
        # x_ma = self.ma_in(x)
        # x_ma = F.interpolate(x_ma, (H*self.upscale, W*self.upscale), mode='bicubic', align_corners=False)

        if self.upsampler == 'pixelshuffle':
            # for classical SR
            x_hit, x_ma = self.conv_first(x).split([48, 12], dim=1)
            # x_ma = F.interpolate(x_ma, (H*self.upscale, W*self.upscale), mode='bicubic', align_corners=False)
            x_hit, x1, x2, x3, x4 = self.forward_features_hit(x_hit)
            x = self.conv_after_body(x_hit) + x
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))
            # y = self.forward_features_ma(x_ma, x1, x2)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR
            x_h, x_m = self.conv_first(x).split([self.embed_dim, self.upper_dim], dim=1)
            # x_m = F.interpolate(x_m, (H*self.upscale, W*self.upscale), mode='bicubic', align_corners=False)
            x_hit, x_mv = self.forward_features(x_h, x_m)
            # x_mv = self.forward_features(x_h, x_m)
            x_hit = self.conv_after_body(x_hit) + x_h
            # x_hit = self.upsample(x_hit)

            x_mv = self.ref(x_mv) + x_m
            # x_mv = self.fusion(x_mv)
            y = self.upsample(torch.concat([x_hit, x_mv], dim=1))

            # x = self.fuse(torch.concat([x_hit, x_mv], dim=1))

            # if self.train:
            #     u1 = self.conv_after_body1(x2) + x_h
            #     u1 = self.upsample1(u1)
            #     u2 = self.conv_after_body2(x4) + x_h
            #     u2 = self.upsample2(u2)

            #     v1 = self.ref1(m2) + x_ma
            #     v1 = self.fusion1(v1)
            #     v2 = self.ref2(m4) + x_ma
            #     v2 = self.fusion2(v2)

            #     y1 = u1 + v1
            #     y2 = u2 + v2

            # y = x_hit + x_mv
        elif self.upsampler == 'nearest+conv':
            # for real-world SR
            x = self.conv_first(x)
            x_hit, x1, x2 = self.forward_features_hit(x)
            x = self.conv_after_body(x_hit) + x
            x = self.conv_before_upsample(x)
            x = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.conv_last(self.lrelu(self.conv_hr(x)))
        else:
            # for image denoising and JPEG compression artifact reduction
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            x = x + self.conv_last(res)


        # y = y / self.img_range + self.mean
        # y = y[:, :, :H*self.upscale, :W*self.upscale]

        # if self.train_phase:
        y = y / self.img_range + self.mean

        return y[:, :, :H*self.upscale, :W*self.upscale]


@ARCH_REGISTRY.register()
class HMCFormer(HMVT):
    """Registered name for the original HMVT main model."""
