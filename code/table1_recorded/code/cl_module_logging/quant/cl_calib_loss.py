import pdcl_recording_hooks as _pdcl_audit
import pdcl_runtime as _pdcl_config
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CLCalibLoss(nn.Module):
    """
    CL-Calib 对比学习损失模块
    论文: "Enhancing Post-training Quantization Calibration through Contrastive Learning"
    """

    def __init__(self, fp_tail_model: nn.Module, tau: float = 0.1,
                 num_neg: Optional[int] = None, normalize: bool = True):
        super().__init__()
        self.fp_tail_model = fp_tail_model
        self.tau = tau
        self.num_neg = num_neg
        self.normalize = normalize

        # 严格冻结FP尾部网络，将其作为纯粹的特征映射器 (g = f[k:]_F)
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

    # 【修改点】：参数由 act_fp 改为已在外部计算好的 v_f
    def forward(self, act_quant: torch.Tensor, v_f: torch.Tensor) -> torch.Tensor:
        B = act_quant.shape[0]
        assert B > 1, "CL-Calib requires batch size > 1 to form negative pairs."

        # 将量化特征(保留梯度)映射到对比空间
        v_q = self._map_features(act_quant)

        # 删除了对 FP 的内部映射，直接使用外部传入的 v_f

        # 计算相似度矩阵 sim[i, j]
        sim = torch.mm(v_q, v_f.t()) / self.tau

        # 提取正样本对 (对角线)
        pos_scores = torch.diagonal(sim)
        pos_loss = -F.logsigmoid(pos_scores).mean()

        # 提取负样本对 (非对角线)
        neg_mask = ~torch.eye(B, dtype=torch.bool, device=act_quant.device)

        if self.num_neg is not None:
            neg_loss_list = []
            for i in range(B):
                neg_sims_i = sim[i][neg_mask[i]]
                if self.num_neg < B - 1:
                    idx = torch.randperm(B - 1, device=act_quant.device)[:self.num_neg]
                    neg_sims_i = neg_sims_i[idx]
                    _pdcl_audit.cl_negative_indices(locals())
                neg_loss_list.append(-F.logsigmoid(-neg_sims_i).mean())
            neg_loss = torch.stack(neg_loss_list).mean()
        else:
            # 默认使用Batch内的所有其他样本作为负例
            neg_sims = sim[neg_mask]
            neg_loss = -F.logsigmoid(-neg_sims).mean()

        _pdcl_audit.cl_objective_components(self,locals())
        return pos_loss + neg_loss