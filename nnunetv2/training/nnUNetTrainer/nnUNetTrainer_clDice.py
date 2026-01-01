import torch
import numpy as np
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.cldice_loss import DC_and_CE_and_clDice_loss

class nnUNetTrainer_clDice(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        
    def _build_loss(self):
        # 1. 准备 Loss 参数
        loss_kwargs = {
            'soft_dice_kwargs': {
                'batch_dice': self.configuration_manager.batch_dice,
                'smooth': 1e-5,
                'do_bg': False,
                'ddp': self.is_ddp 
            },
            'ce_kwargs': {},
            'weight_ce': 1,
            'weight_dice': 1,
            'weight_cldice': 0.4, 
            'ignore_label': self.label_manager.ignore_label
        }
        
        # 2. 实例化自定义 Loss
        loss = DC_and_CE_and_clDice_loss(**loss_kwargs)
        
        # 3. 包装 Deep Supervision (深监督)
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            
            # 权重计算 (与 nnUNet 默认保持一致)
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0 
            weights = weights / weights.sum()
            
            return DeepSupervisionWrapper(loss, weights)
        
        return loss