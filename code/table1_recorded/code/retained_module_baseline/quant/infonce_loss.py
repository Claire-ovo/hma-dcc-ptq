import torch
import torch.nn as nn
import torch.nn.functional as F

class InfoNCELoss(nn.Module):
    """
    标准 InfoNCE 损失模块 (配合静态全局记忆库)
    对应你的创新点：打破 Batch Size 限制，提供海量负样本，实现全局概率竞争。
    """

    def __init__(self, fp_tail_model: nn.Module, tau: float = 0.1, normalize: bool = True):
        super().__init__()
        self.fp_tail_model = fp_tail_model
        self.tau = tau
        self.normalize = normalize

        # 严格冻结 FP 尾部网络，将其作为纯粹的特征映射器 (Teacher / 绝对锚点)
        for p in self.fp_tail_model.parameters():
            p.requires_grad_(False)
        self.fp_tail_model.eval()

    def _map_features(self, act: torch.Tensor) -> torch.Tensor:
        v = self.fp_tail_model(act)
        if v.dim() > 2:
            v = v.flatten(1)
        if self.normalize:
            v = F.normalize(v, dim=-1, p=2)
        return v

    def forward(self, act_quant: torch.Tensor, v_f_global: torch.Tensor, batch_idx: torch.Tensor) -> torch.Tensor:
        """
        :param act_quant: 当前 Batch 的量化激活特征，尺寸如 [B, C, H, W]
        :param v_f_global: 全局记忆库中预计算的全体 FP 特征，尺寸如 [N, Dim] (N 通常为 1024)
        :param batch_idx: 当前 Batch 的样本在全局记忆库中的真实索引，尺寸 [B]
        """
        # 1. 将当前 Batch 的量化特征映射到对比空间 (Student)
        v_q = self._map_features(act_quant)  # [B, Dim]

        # 2. 计算全局相似度矩阵 (Global Similarity Matrix)
        # v_q: [B, Dim] 与 v_f_global.t(): [Dim, N] 进行矩阵乘法
        # 结果 sim 的尺寸为 [B, N]，代表当前 batch 中的每一个量化特征，
        # 都与全局记忆库里的 N 个(例如1024个)特征进行了余弦相似度计算！
        sim = torch.mm(v_q, v_f_global.t()) / self.tau

        # 3. 标准 InfoNCE 损失 (Softmax over many negatives)
        # sim 矩阵的每一行是一个样本对 N 个全局特征的相似度（Logits）
        # batch_idx 恰好指明了哪一个索引是它的真正全精度“原配”（正样本 Label）
        # F.cross_entropy 内部自带 LogSoftmax，强制正样本概率趋近 1，其余 1023 个负样本概率趋近 0
        loss = F.cross_entropy(sim, batch_idx)

        return loss