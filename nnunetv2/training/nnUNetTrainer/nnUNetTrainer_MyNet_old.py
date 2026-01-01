from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import torch
# 引用新的“复刻版”网络
from nnunetv2.myNet.my_vanilla_unet import MyVanillaUNet 

class nnUNetTrainer_MyNet(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        
        # === 1. 开启深监督 (Deep Supervision) ===
        # 这是 nnU-Net 性能好的关键之一
        self.enable_deep_supervision = True
        
        # 实验 epoch
        self.num_epochs = 120
        
    def build_network_architecture(self, architecture_class_name: str, arch_init_kwargs: dict, arch_init_kwargs_req_import: list, num_input_channels: int, num_output_channels: int, enable_deep_supervision: bool = True):
        
        # === 2. 实例化复刻版网络 ===
        network = MyVanillaUNet(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision 
        )
        
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("  成功加载: MyVanillaUNet (复刻官方结构, Deep Supervision ON)  ")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        return network
    
    # === 注意 ===
    # 这里我们不需要重写 set_deep_supervision_enabled
    # 因为 MyVanillaUNet 逻辑简单，我们在 __init__ 里写死了 deep_supervision=True
    # nnUNetTrainer 默认的 set_deep_supervision_enabled 是去改 self.network.decoder.deep_supervision
    # 既然我们的网络没有 decoder 属性，调用它会报错。
    # 所以：我们还是要重写它，防止报错，但逻辑要改一下。
    
    def set_deep_supervision_enabled(self, enabled: bool):
        # 直接修改我们网络里的属性
        if hasattr(self.network, 'deep_supervision'):
            self.network.deep_supervision = enabled