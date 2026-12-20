"""Extreme Parkour 风格的轻量深度视觉编码器（CNN + GRU）。

用于两阶段蒸馏（Stage 2 Student）：
- 输入：低清预处理深度图 [B, 1, 27, 48] + 本体状态 [B, proprio_dim]
- 输出：紧凑地形隐向量 latent [B, latent_dim]（以及更新后的 GRU 隐状态）
- 特点：不依赖里程计建图，抗打滑、抗空洞与异步帧延迟，适合 Jetson 实时推理。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class D430DepthEncoder(nn.Module):
    """将 D430 低清深度图 [B, H, W] / [B, 1, H, W] 与本体状态编码为时序地形隐向量。"""

    def __init__(
        self,
        height: int = 27,
        width: int = 48,
        proprio_dim: int = 25,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        gru_layers: int = 1,
    ):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.proprio_dim = int(proprio_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru_layers = int(gru_layers)

        # 轻量 2D CNN（适合 27x48 输入，参数少、推理快）
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.height, self.width)
            cnn_out_dim = int(self.cnn(dummy).shape[-1])

        self.fusion = nn.Sequential(
            nn.Linear(cnn_out_dim + self.proprio_dim, self.hidden_dim),
            nn.ELU(),
        )
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.gru_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((self.gru_layers, batch_size, self.hidden_dim), device=device, dtype=dtype)

    def reset_hidden(self, hidden: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """在环境 reset/done 时清零对应环境的 GRU 记忆。"""
        if hidden is None or dones is None or not dones.any():
            return hidden
        mask = (~dones.bool()).view(1, -1, 1).to(hidden.dtype)
        return hidden * mask

    def forward(
        self,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """单步前向推理。

        Args:
            depth: [B, H, W] 或 [B, 1, H, W] 归一化深度图
            proprio: [B, proprio_dim] 本体观测
            hidden: [gru_layers, B, hidden_dim] 可选 GRU 隐状态
        Returns:
            latent: [B, latent_dim]
            next_hidden: [gru_layers, B, hidden_dim]
        """
        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        bsz = depth.shape[0]
        if hidden is None:
            hidden = self.init_hidden(bsz, device=depth.device, dtype=depth.dtype)
        vis_feat = self.cnn(depth)
        fused = self.fusion(torch.cat([vis_feat, proprio], dim=-1)).unsqueeze(1)
        seq_out, next_hidden = self.gru(fused, hidden)
        latent = self.head(seq_out.squeeze(1))
        return latent, next_hidden
