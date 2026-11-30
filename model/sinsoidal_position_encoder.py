import torch
import torch.nn as nn
import math

from model.moe_octree_config import MoeOctreeConfig


class SinusoidalPositionalEncoding3D(nn.Module):
    def __init__(self, config: MoeOctreeConfig):
        super().__init__()
        self.d_model = config.pos_embedding_dim
        self.max_len = config.pos_max_len
        self.base = config.pos_base

        # === 提前构建 div_term ===
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(self.base) / self.d_model))
        # 保存 div_term 供3D使用
        self.register_buffer('div_term', div_term)

    def forward(self, coords):
        """
        coords: Tensor [N,K, 3]  -> (x, y, z)
        输出: [N, d_model * 3]
        """
        x, y, z = coords[:, :, -1, 0], coords[:, :, -1, 1], coords[:, :, -1, 2]

        # broadcast shape: [N, len(div_term)]
        sin_x = torch.sin(x.unsqueeze(-1) * self.div_term)
        cos_x = torch.cos(x.unsqueeze(-1) * self.div_term)
        sin_y = torch.sin(y.unsqueeze(-1) * self.div_term)
        cos_y = torch.cos(y.unsqueeze(-1) * self.div_term)
        sin_z = torch.sin(z.unsqueeze(-1) * self.div_term)
        cos_z = torch.cos(z.unsqueeze(-1) * self.div_term)

        # 拼接 -> [N, d_model * 3]
        pos_emb = torch.cat([sin_x, cos_x, sin_y, cos_y, sin_z, cos_z], dim=-1)
        return pos_emb
