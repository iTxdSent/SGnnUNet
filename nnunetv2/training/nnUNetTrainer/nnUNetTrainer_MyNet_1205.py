import numpy as np
import torch
import torch.nn.functional as F

# ---- autocast (兼容 torch>=2.0 与旧版) ----
try:
    # torch>=2.0 推荐
    from torch.amp import autocast as autocast_amp
    _AUTOCAST_NEEDS_DEVICE_TYPE = True
except Exception:
    # 兼容旧版
    from torch.cuda.amp import autocast as autocast_amp
    _AUTOCAST_NEEDS_DEVICE_TYPE = False


try:
    # nnUNet 里有 dummy_context（CPU/MPS 时避免 autocast 报错）
    from nnunetv2.utilities.helpers import dummy_context
except Exception:
    # 极端情况下兜底
    from contextlib import contextmanager
    @contextmanager
    def dummy_context():
        yield

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.myNet.my_unet_pph_sigm import MyUNetWithPPHSGIM


try:
    from skimage.morphology import skeletonize
except Exception:
    skeletonize = None


class nnUNetTrainer_MyNet(nnUNetTrainer):
    """
    目标：
      - 推理/验证保持 nnUNet 原样（network.eval() 时网络只返回 seg outputs）
      - 训练阶段附加 skeleton loss（来自 PPH 输出的 skel_logits）
    """

    # 你可以在这里调权重，先建议从很小开始，避免把主任务“拖歪”
    skel_loss_weight = 0.1
    skel_bce_weight = 1.0
    skel_dice_weight = 1.0

    # PPH 输出通道数（Cp）
    prior_channels = 4

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> torch.nn.Module:
        """
        nnUNetv2 默认实现是 get_network_from_plans(...). 这里替换成你的网络。
        该静态方法是 nnUNetTrainer 构建网络的关键入口。 
        """
        # 尽量从 plans 里拿 features_per_stage，确保与你数据集规划接近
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

    def _make_skeleton_target(self, target, out_hw):
        """
        从 nnUNet 的 target（已完成裁剪/翻转/增强后的 batch target）在线提取 skeleton。
        - target 可能是 tensor 或 list[tensor]（deep supervision）
        - out_hw 是 skeleton head 的空间尺寸
        """
        if isinstance(target, list):
            gt = target[0]  # 通常为最高分辨率标签，与 output[0] 对齐
        else:
            gt = target

        # gt: (B,1,H,W) 或 (B,H,W)
        if gt.ndim == 4 and gt.shape[1] == 1:
            gt = gt[:, 0]

        gt_bin = (gt > 0).float().unsqueeze(1)  # (B,1,H,W)

        # 先用 nearest 下采样到 skeleton head 尺度，再 skeletonize（避免 “骨架下采样后消失” 的常见问题）
        gt_ds = F.interpolate(gt_bin, size=out_hw, mode='nearest')  # (B,1,h,w)
        gt_np = gt_ds[:, 0].detach().cpu().numpy() > 0.5  # (B,h,w) bool

        if skeletonize is None:
            # 兜底：没有 skimage 的情况下，退化为“前景本身”
            skel_np = gt_np.astype(np.float32)
        else:
            skel_list = []
            for b in range(gt_np.shape[0]):
                skel_list.append(skeletonize(gt_np[b]).astype(np.float32))
            skel_np = np.stack(skel_list, axis=0)  # (B,h,w)

        skel = torch.from_numpy(skel_np).unsqueeze(1)  # (B,1,h,w) CPU tensor
        return skel

    @staticmethod
    def _dice_loss_from_logits(logits, target, eps=1e-6):
        prob = torch.sigmoid(logits)
        # (B,1,H,W) -> per-sample dice
        inter = (prob * target).sum(dim=(2, 3))
        den = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2 * inter + eps) / (den + eps)
        return (1.0 - dice).mean()

    def train_step(self, batch: dict) -> dict:
        """
        基于 nnUNetv2 原始逻辑，最小改动：
          - 拆包网络输出 (seg_outputs, skel_logits)
          - seg loss 仍然走 self.loss（nnUNet 原来的 dice+ce / deep supervision wrapper）
          - 额外加 skeleton loss
        nnUNet 默认 train_step 的关键结构就是 output=self.network(data); l=self.loss(output,target)。 
        """
        data = batch['data']
        target = batch['target']

        # skeleton target 在送 GPU 前从 target 生成（target 已包含所有增强的结果，因此不会与裁剪/翻转错位）
        # 注意：deep supervision target 是 list 时，我们只用 target[0] 生成骨架
        # skel_target 之后会被送到 GPU
        self.optimizer.zero_grad(set_to_none=True)

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        use_amp = (self.device.type == 'cuda') and (self.grad_scaler is not None)

        if use_amp:
            if _AUTOCAST_NEEDS_DEVICE_TYPE:
                # torch.amp.autocast
                amp_ctx = autocast_amp(device_type='cuda', enabled=True)
            else:
                # torch.cuda.amp.autocast（旧版：不传 device_type）
                amp_ctx = autocast_amp(enabled=True)
        else:
            amp_ctx = dummy_context()

        with amp_ctx:
            output = self.network(data)
            #...
            # output 在训练态是 (seg_outputs, skel_logits)
            if isinstance(output, tuple) and len(output) == 2:
                seg_outputs, skel_logits = output
            else:
                seg_outputs, skel_logits = output, None

            # 对齐 deep supervision：nnUNet 的 target 可能是 list，长度未必等于你网络提供的所有输出头数量
            seg_for_loss = seg_outputs
            if isinstance(target, list):
                if not isinstance(seg_outputs, list):
                    raise RuntimeError("Deep supervision target is list, but network returned non-list seg outputs.")
                seg_for_loss = seg_outputs[:len(target)]
            else:
                if isinstance(seg_outputs, list):
                    seg_for_loss = seg_outputs[0]

            l_seg = self.loss(seg_for_loss, target)

            l_skel = 0.0
            if skel_logits is not None:
                skel_t_cpu = self._make_skeleton_target(
                    target=target,
                    out_hw=skel_logits.shape[-2:]
                )
                skel_t = skel_t_cpu.to(self.device, non_blocking=True)

                l_bce = F.binary_cross_entropy_with_logits(skel_logits, skel_t)
                l_dice = self._dice_loss_from_logits(skel_logits, skel_t)

                l_skel = self.skel_loss_weight * (self.skel_bce_weight * l_bce + self.skel_dice_weight * l_dice)

            l = l_seg + l_skel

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

        out = {
            'loss': l.detach().cpu().numpy(),
            'loss_seg': float(l_seg.detach().cpu().numpy()),
        }
        if skel_logits is not None:
            out['loss_skel'] = float(torch.as_tensor(l_skel).detach().cpu().numpy())
        return out
