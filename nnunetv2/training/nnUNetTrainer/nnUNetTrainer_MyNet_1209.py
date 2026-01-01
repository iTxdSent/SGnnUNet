import numpy as np
import torch
import torch.nn.functional as F

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.myNet.my_unet_pph_sigm import MyUNetWithPPHSGIM

# ---- autocast (兼容 torch>=2.0 与旧版) ----
try:
    from torch.amp import autocast as autocast_amp
    _AUTOCAST_NEEDS_DEVICE_TYPE = True
except Exception:
    from torch.cuda.amp import autocast as autocast_amp
    _AUTOCAST_NEEDS_DEVICE_TYPE = False

try:
    from nnunetv2.utilities.helpers import dummy_context
except Exception:
    from contextlib import contextmanager
    @contextmanager
    def dummy_context():
        yield

# skeletonize (CPU)
try:
    from skimage.morphology import skeletonize
except Exception:
    skeletonize = None


class nnUNetTrainer_MyNet(nnUNetTrainer):
    """
    目标：
      - 训练时：网络返回 (seg_outputs, skel_logits)，在 train_step 里额外加 skeleton loss
      - 骨架 GT 在 CPU 上由 batch['target'] 生成，避免 GPU↔CPU 同步点
      - 不改 nnUNet 的默认 logging（先确保能稳定训练 + 速度恢复）
    """
    skel_loss_weight = 0.1
    skel_bce_weight = 1.0
    skel_dice_weight = 1.0
    prior_channels = 4

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> torch.nn.Module:
        filters = None
        if isinstance(arch_init_kwargs, dict):
            filters = arch_init_kwargs.get("features_per_stage", None)

        net = MyUNetWithPPHSGIM(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            prior_channels=nnUNetTrainer_MyNet.prior_channels,
            filters=filters
        )
        return net

    def _make_skeleton_target_cpu(self, target_cpu, out_hw):
        """
        只接收 CPU target（即 batch['target'] 原始对象），在 CPU 上完成：
          - (gt > 0) 二值化
          - 下采样到 skel head 尺度
          - skeletonize（若可用）
        返回 CPU tensor: (B,1,h,w)
        """
        if isinstance(target_cpu, list):
            gt = target_cpu[0]
        else:
            gt = target_cpu

        # gt: (B,1,H,W) or (B,H,W)
        if gt.ndim == 4 and gt.shape[1] == 1:
            gt = gt[:, 0]

        gt_bin = (gt > 0).float().unsqueeze(1)  # CPU (B,1,H,W)

        # CPU 上插值，不触发 GPU 同步
        gt_ds = F.interpolate(gt_bin, size=out_hw, mode='nearest')  # CPU (B,1,h,w)

        gt_np = (gt_ds[:, 0].numpy() > 0.5)  # CPU numpy (B,h,w)
        if skeletonize is None:
            skel_np = gt_np.astype(np.float32)
        else:
            skel_np = np.stack([skeletonize(gt_np[b]).astype(np.float32) for b in range(gt_np.shape[0])], axis=0)

        skel = torch.from_numpy(skel_np).unsqueeze(1)  # CPU (B,1,h,w)
        return skel

    @staticmethod
    def _dice_loss_from_logits(logits, target, eps=1e-6):
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=(2, 3))
        den = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2 * inter + eps) / (den + eps)
        return (1.0 - dice).mean()

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target_cpu = batch['target']  # 关键：保留 CPU target，skeleton GT 从这里生成

        self.optimizer.zero_grad(set_to_none=True)

        data = data.to(self.device, non_blocking=True)

        # seg loss 的 target 仍然按 nnUNet 默认逻辑搬到 GPU
        if isinstance(target_cpu, list):
            target = [i.to(self.device, non_blocking=True) for i in target_cpu]
        else:
            target = target_cpu.to(self.device, non_blocking=True)

        use_amp = (self.device.type == 'cuda') and (self.grad_scaler is not None)
        if use_amp:
            if _AUTOCAST_NEEDS_DEVICE_TYPE:
                amp_ctx = autocast_amp(device_type='cuda', enabled=True)
            else:
                amp_ctx = autocast_amp(enabled=True)
        else:
            amp_ctx = dummy_context()

        with amp_ctx:
            output = self.network(data)
            if isinstance(output, tuple) and len(output) == 2:
                seg_outputs, skel_logits = output
            else:
                seg_outputs, skel_logits = output, None

            # deep supervision 对齐
            if isinstance(target, list):
                if not isinstance(seg_outputs, list):
                    raise RuntimeError("Deep supervision target is list, but network returned non-list seg outputs.")
                seg_for_loss = seg_outputs[:len(target)]
            else:
                seg_for_loss = seg_outputs[0] if isinstance(seg_outputs, list) else seg_outputs

            l_seg = self.loss(seg_for_loss, target)

        # skeleton loss：移出 autocast；GT 在 CPU 上生成，再搬到 GPU
        l_skel = torch.zeros((), device=self.device)
        if (skel_logits is not None) and (self.skel_loss_weight > 0):
            with torch.no_grad():
                skel_t_cpu = self._make_skeleton_target_cpu(target_cpu, skel_logits.shape[-2:])
            skel_t = skel_t_cpu.to(self.device, non_blocking=True, dtype=skel_logits.dtype)

            l_bce = F.binary_cross_entropy_with_logits(skel_logits, skel_t)
            l_dice = self._dice_loss_from_logits(skel_logits.float(), skel_t.float())

            l_skel = self.skel_loss_weight * (self.skel_bce_weight * l_bce + self.skel_dice_weight * l_dice)

        l = l_seg + l_skel

        # backward / step
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        # 按 nnUNet 约定返回 loss（numpy 标量）
        return {'loss': l.detach().cpu().numpy()}
