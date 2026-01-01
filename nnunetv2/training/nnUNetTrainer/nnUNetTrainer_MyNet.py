import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.myNet.my_unet_pph_sigm import MyUNetWithPPHSGIM
from skimage.morphology import skeletonize, binary_opening, disk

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

# skeletonize & distance transform (CPU)
try:
    from skimage.morphology import skeletonize
    # 引入距离变换，用于生成 Gaussian Heatmap
    from scipy.ndimage import distance_transform_edt
except Exception:
    skeletonize = None
    distance_transform_edt = None


class nnUNetTrainer_MyNet(nnUNetTrainer):
    """
    改进版 Trainer (v2.0):
      1. 软骨架标签 (Gaussian Heatmap Target)
      2. 动态权重衰减 (Loss Annealing): 训练后期降低骨架 Loss 权重，防止过拟合
      3. 规范的 __init__ 初始化
    """
    
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):
        """
        严格遵循 nnUNetTrainer 的初始化签名，并添加自定义参数
        """
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        
        # --- 自定义超参数 ---
        # 初始骨架 Loss 权重 (训练开始时为 1.0)
        self.initial_skel_weight = 1.0
        # 骨架 Loss 内部组件权重
        self.skel_bce_weight = 1.0
        self.skel_dice_weight = 1.0
        
        # PPH 模块的通道数
        self.prior_channels = 4
        
        # 高斯热图的 sigma，控制“骨架”的粗细 (像素单位)
        self.heatmap_sigma = 1.0 
        
        # 记录当前的骨架权重用于日志 (可选)
        self.current_skel_weight = self.initial_skel_weight

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> torch.nn.Module:
        """
        构建包含 PPH 和 SGIM 的改进版 UNet
        注意：prior_channels 需要硬编码或从 kwargs 获取，这里简化处理直接传参
        """
        filters = None
        if isinstance(arch_init_kwargs, dict):
            filters = arch_init_kwargs.get("features_per_stage", None)

        # 实例化自定义网络
        net = MyUNetWithPPHSGIM(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            prior_channels=4, # 对应 __init__ 中的设置
            filters=filters
        )
        return net

    def _make_skeleton_target_cpu(self, target_cpu, out_hw):
        """
        在 CPU 上动态生成软骨架标签 (Gaussian Heatmap)。
        流程：GT -> Skeletonize -> Distance Transform -> Gaussian Exp -> Tensor
        返回: (B, 1, h, w) 范围 [0, 1] 的浮点数
        """
        if isinstance(target_cpu, list):
            gt = target_cpu[0]
        else:
            gt = target_cpu

        # gt: (B,1,H,W) or (B,H,W)
        if gt.ndim == 4 and gt.shape[1] == 1:
            gt = gt[:, 0]

        # 1. 生成二值化 mask (CPU)
        gt_bin = (gt > 0).float().unsqueeze(1)  # (B,1,H,W)
        
        # 2. 下采样到 PPH 输出尺寸
        gt_ds = F.interpolate(gt_bin, size=out_hw, mode='nearest')  # (B,1,h,w)
        gt_np = (gt_ds[:, 0].numpy() > 0.5)  # numpy bool (B,h,w)

        # 3. 制作 Heatmap
        heatmap_np = np.zeros_like(gt_np, dtype=np.float32)

        if skeletonize is not None and distance_transform_edt is not None:
            for b in range(gt_np.shape[0]):
                if gt_np[b].sum() > 0:
                    # 【新增】: 先做开运算，去除边缘毛刺，让骨架更平滑
                    # disk(2) 表示半径为2的圆结构元素，能抹平小的突出部
                    clean_mask = binary_opening(gt_np[b], footprint=disk(2))
                    
                    # 提取骨架 (使用平滑后的 mask)
                    skel_1px = skeletonize(clean_mask)
                    
                    if skel_1px.sum() > 0:
                        # b. 计算距离场：计算每个像素到最近骨架点的距离
                        # distance_transform_edt 输入 1-skel，则计算的是到 "非背景"(即骨架) 的距离
                        # 注意：skeletonize 结果中 True 是骨架。
                        # 我们需要计算每个像素点到最近 True 点的距离。
                        # edt 计算的是到 zero 值的距离，所以我们要把骨架设为 0 (False)，背景设为 1 (True)
                        dist = distance_transform_edt(1 - skel_1px.astype(np.float32))
                        
                        # c. 转为高斯热图: exp( -dist^2 / (2 * sigma^2) )
                        heatmap_np[b] = np.exp( - (dist ** 2) / (2 * (self.heatmap_sigma ** 2)))
                    else:
                        # 如果提取不出骨架（如纯圆点），退化为原始 mask 的热图或保持全黑
                        # 简单处理：使用原始 mask
                        heatmap_np[b] = gt_np[b].astype(np.float32)
        else:
            # Fallback: 如果没有 skimage/scipy，直接用二值 mask
            heatmap_np = gt_np.astype(np.float32)

        skel_target = torch.from_numpy(heatmap_np).unsqueeze(1) # (B,1,h,w)
        return skel_target

    @staticmethod
    def _soft_dice_loss(logits, target, eps=1e-6):
        """
        适用于 Soft Target [0,1] 的 Dice Loss
        """
        probs = torch.sigmoid(logits)
        
        numerator = 2. * (probs * target).sum(dim=(2, 3))
        denominator = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        
        return (1. - (numerator + eps) / (denominator + eps)).mean()

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target_cpu = batch['target']

        self.optimizer.zero_grad(set_to_none=True)

        # -----------------------------------------------
        # 关键改进：动态权重衰减 (Loss Annealing)
        # -----------------------------------------------
        # 策略：Poly Decay -> w = w_init * (1 - epoch/max_epoch)^0.9
        # 这会让骨架 Loss 在训练初期主导（学结构），后期逐渐消失（学细节）
        current_epoch = self.current_epoch
        max_epochs = self.num_epochs
        
        if max_epochs > 0:
            alpha = (1 - current_epoch / max_epochs) ** 0.9
            self.current_skel_weight = self.initial_skel_weight * alpha
        else:
            self.current_skel_weight = self.initial_skel_weight

        # 搬运数据
        data = data.to(self.device, non_blocking=True)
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

        # ---------------- Forward Pass ----------------
        with amp_ctx:
            output = self.network(data)
            
            # 解析输出：如果是 Tuple 说明有骨架输出
            if isinstance(output, tuple) and len(output) == 2:
                seg_outputs, skel_logits = output
            else:
                seg_outputs, skel_logits = output, None

            # Deep Supervision 对齐
            if isinstance(target, list):
                if not isinstance(seg_outputs, list):
                    raise RuntimeError("DS target is list but output is not.")
                seg_for_loss = seg_outputs[:len(target)]
            else:
                seg_for_loss = seg_outputs[0] if isinstance(seg_outputs, list) else seg_outputs

            # 1. 主任务 Loss (Seg)
            l_seg = self.loss(seg_for_loss, target)

        # ---------------- Auxiliary Loss (Skeleton) ----------------
        l_skel = torch.zeros((), device=self.device)
        
        # 只有当网络输出骨架 且 权重足够大时才计算（节省计算量）
        if (skel_logits is not None) and (self.current_skel_weight > 1e-4):
            # 2.1 动态生成 Target (CPU上进行，避免GPU同步等待)
            with torch.no_grad():
                skel_t_cpu = self._make_skeleton_target_cpu(target_cpu, skel_logits.shape[-2:])
            
            skel_t = skel_t_cpu.to(self.device, non_blocking=True, dtype=skel_logits.dtype)

            # 2.2 计算 Loss
            # BCE (像素级分类/回归)
            l_bce = F.binary_cross_entropy_with_logits(skel_logits, skel_t)
            # Soft Dice (整体结构)
            l_dice = self._soft_dice_loss(skel_logits.float(), skel_t.float())

            # 2.3 加权
            l_skel = self.current_skel_weight * (self.skel_bce_weight * l_bce + self.skel_dice_weight * l_dice)

        l_total = l_seg + l_skel

        # ---------------- Backward & Optimizer ----------------
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l_total).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l_total.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        # 返回 Loss 供 Log 使用
        return {'loss': l_total.detach().cpu().numpy()}