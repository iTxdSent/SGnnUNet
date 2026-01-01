# predict_and_process.py

import os
import torch
import numpy as np
import cv2
import pdb
from skimage.morphology import skeletonize
import json
from tqdm import tqdm
from collections import defaultdict
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor  # 确保 nnunet_predictor.py 在同一目录或在 Python 路径中

def mask2measure(mask, start=0, end=200):
 
    # 骨架化
    mask = mask > 0
    skeleton = skeletonize(mask)
    
    # 获取骨架坐标
    y, x = skeleton.nonzero()
    points = np.stack([x, y]).T  
    
    height, width = mask.shape[0], mask.shape[1]
    ths = list(range(start, end))  # 遍历厚度
    
    current_score = float('inf')  # 初始化最大值
    optimized_diameter = None  # 初始化最优直径：null
    
    for thickness in ths:
        # 全黑背景
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 根据骨架和厚度拟合血管
        cv2.polylines(bg, [points], isClosed=False, color=(255, 255, 255), thickness=thickness)
        
        gray_image = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        fitted_mask = gray_image > 0  # 拟合出来的mask
        
        # XOR操作找到差异
        difference_21 = np.bitwise_xor(mask, fitted_mask)
        score = np.sum(difference_21)  # 越小越好
  
        # 如果分数更好，更新优化的直径
        if score < current_score:
            current_score = score
            optimized_diameter = thickness
            optimized_fitted_mask = fitted_mask
    #(720,960)
    if optimized_diameter is not None:
        return optimized_diameter, optimized_fitted_mask, skeleton
    else:
        raise ValueError('No optimized diameter was found.')

def main():
    # 配置参数
    model_training_output_dir = '/data0/users/liuxiangdong/code/nnUNet/nnUNet_results/Dataset121_mutiSegmentation/nnUNetTrainer__nnUNetPlans__2d'  # 替换为实际路径
    #use_folds = 'all'  # or [0, 1, 2]
    use_folds = [0,1,2,3,4]
    checkpoint_name = 'checkpoint_final.pth'  
    
    input_folder = '/data0/users/liuxiangdong/code/nnUNet/nnUNet_raw/Dataset121_mutiSegmentation/imagesTs' 
    output_folder = '/data0/users/liuxiangdong/code/nnUNet/nnUNet_predict_results/Dataset121_results_ppp' 
    optimized_diameter_json_path = os.path.join(output_folder, 'optimized_diameters.json') 
    
    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)
    
    # 初始化 nnUNetPredictor
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=True,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        verbose=True,
        verbose_preprocessing=True,
        allow_tqdm=True
    )
    
    # 加载训练好的模型
    predictor.initialize_from_trained_model_folder(
        model_training_output_dir=model_training_output_dir,
        use_folds=use_folds,
        checkpoint_name=checkpoint_name
    )
    
    # 执行预测，预测结果将保存到 output_folder
    print("开始进行模型预测...")
    #pdb.set_trace()
     # variant 2.5, returns segmentations

    # predicted_segmentations = predictor.predict_from_files(list_of_lists_or_source_folder=input_folder,
    #                                                        output_folder_or_list_of_truncated_output_files=None,
    #                                                        save_probabilities=True, overwrite=True,
    #                                                        num_processes_preprocessing=2,
    #                                                        num_processes_segmentation_export=2,
    #                                                        folder_with_segs_from_prev_stage=None, num_parts=1,
    #                                                        part_id=0)

    # print(predicted_segmentations)
    predictor.predict_from_files(
        list_of_lists_or_source_folder=input_folder,
        output_folder_or_list_of_truncated_output_files=output_folder,
        save_probabilities=False,     
        overwrite=True,               
        num_processes_preprocessing=4, 
        num_processes_segmentation_export=4, # 根据CPU核心数调整
        folder_with_segs_from_prev_stage=None,  # 级联模型 提供前一阶段的分割结果文件夹
        num_parts=1,                   # 分布式处理的总部分数
        part_id=0                      # 当前部分的编号
    )
    print("模型预测完成")
    
    # 初始化 JSON 数据
    optimized_diameters = defaultdict(dict)

    # 打开 dataset.json
    json_path = os.path.join(output_folder, "dataset.json")
    with open(json_path, 'r') as file:
        data = json.load(file)
    reversed_labels = {v: k for k, v in data['labels'].items()}

    print("开始对预测的 mask 进行骨架提取和拟合...")
    for filename in tqdm(os.listdir(output_folder)):
        if filename.endswith('.png'):
            mask_path = os.path.join(output_folder, filename)
            try:
                
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                masktypes = np.unique(mask)
                if masktypes.size > 0:  
                    max_value = np.max(masktypes)
                mask0 = np.zeros_like(mask, dtype=mask.dtype) #新的背景，不断往上加数据
                #720 960


                optimized_diameter = [0]

                image_name = os.path.splitext(filename)[0]

                for pix in range(1,max_value+1):
                    #pdb.set_trace()
                    mask_i = np.where(mask == pix, mask, 0)
                    #print("maskishape:",mask_i.shape)
                    diam, optimized_fitted_mask, _ = mask2measure(mask_i)
                    optimized_diameter.append(diam)
                    
                    mask0 = np.where(optimized_fitted_mask != 0, optimized_fitted_mask, mask0)

                    # 直接通过值查找键
                    pix_name = reversed_labels.get(pix)
                    optimized_diameters[image_name][pix_name] = optimized_diameter[pix]


                 # 保存新的 mask，覆盖原有文件或另存为新文件
                mask_filename = f"{os.path.splitext(filename)[0]}_0.png"
                save_path = os.path.join(output_folder, mask_filename)
                print(mask_filename)
                if mask0.dtype != np.uint8:
                    mask0 = mask0.astype(np.uint8)
                cv2.imwrite(save_path, mask0)                
            except Exception as e:
                print(f"处理 {filename} 时出错: {e}")
                continue
    
    # 保存 optimized_diameter 到 JSON 文件
    with open(optimized_diameter_json_path, 'w') as json_file:
        json.dump(optimized_diameters, json_file, indent=4)
    
    print(f"所有优化直径已保存到 {optimized_diameter_json_path}")
    print("骨架提取和拟合完成。")

if __name__ == "__main__":
    main()