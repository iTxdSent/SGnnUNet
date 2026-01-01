import numpy as np
import torch
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.base_data_loader import nnUNetDataLoaderBase
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset


class nnUNetDataLoader2D(nnUNetDataLoaderBase):
    def generate_train_batch(self):
        selected_keys = self.get_indices()
        # preallocate memory for data and seg
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []
        
        # [新增] 初始化关键点容器
        keypoints_batch = []
        presence_masks_batch = []

        for j, current_key in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training
            force_fg = self.get_do_oversample(j)
            
            # [修改] 接收 4 个返回值 (确保 load_case 已修改)
            data, seg, properties, lmks = self._data.load_case(current_key)
            # lmks shape: (2, 128, 2) -> (y, x)
            
            # [新增] 获取血管存在掩码 (从 properties 中拿，由 load_case 注入)
            # 如果 properties 里没有，默认全存在 (兜底)
            mask = properties.get('shape_present_mask', np.ones(2, dtype=np.float32))
            presence_masks_batch.append(mask)
            
            case_properties.append(properties)

            # select a class/region first... (保持原有逻辑不变)
            if not force_fg:
                if self.has_ignore:
                    selected_class_or_region = self.annotated_classes_key if (
                            len(properties['class_locations'][self.annotated_classes_key]) > 0) else None
                else:
                    selected_class_or_region = None
            else:
                # filter out all classes that are not present here
                eligible_classes_or_regions = [i for i in properties['class_locations'].keys() if len(properties['class_locations'][i]) > 0]
                tmp = [i == self.annotated_classes_key if isinstance(i, tuple) else False for i in eligible_classes_or_regions]
                if any(tmp):
                    if len(eligible_classes_or_regions) > 1:
                        eligible_classes_or_regions.pop(np.where(tmp)[0][0])

                selected_class_or_region = eligible_classes_or_regions[np.random.choice(len(eligible_classes_or_regions))] if \
                    len(eligible_classes_or_regions) > 0 else None

            if selected_class_or_region is not None:
                selected_slice = np.random.choice(properties['class_locations'][selected_class_or_region][:, 1])
            else:
                selected_slice = np.random.choice(len(data[0]))

            # 保持原有切片逻辑
            data = data[:, selected_slice]
            seg = seg[:, selected_slice]

            # 保持原有 class_locations 更新逻辑
            class_locations = {
                selected_class_or_region: properties['class_locations'][selected_class_or_region][properties['class_locations'][selected_class_or_region][:, 1] == selected_slice][:, (0, 2, 3)]
            } if (selected_class_or_region is not None) else None

            shape = data.shape[1:]
            dim = len(shape)
            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg if selected_class_or_region is not None else False,
                                               class_locations, overwrite_class=selected_class_or_region)

            # 保持原有 Crop & Pad 逻辑
            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple([slice(0, data.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            data = data[this_slice]

            this_slice = tuple([slice(0, seg.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            seg = seg[this_slice]

            padding = [(-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0)) for i in range(dim)]
            data_all[j] = np.pad(data, ((0, 0), *padding), 'constant', constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), 'constant', constant_values=-1)
            
            # [新增] 处理关键点裁剪与对齐 ================================
            # 逻辑：关键点坐标(Patch系) = 关键点坐标(原图系) - BBox起始点
            # 这里的 bbox_lbs 是 (y_min, x_min)
            
            lmks_cropped = lmks.copy()
            lmks_flat = lmks_cropped.reshape(-1, 2) # (256, 2)
            
            # 执行减法 (利用广播机制)
            # bbox_lbs[0] 是 y轴偏移, bbox_lbs[1] 是 x轴偏移
            lmks_flat[:, 0] -= bbox_lbs[0]
            lmks_flat[:, 1] -= bbox_lbs[1]
            
            keypoints_batch.append(lmks_flat)
            # ========================================================

        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    data_all = torch.from_numpy(data_all).float()
                    seg_all = torch.from_numpy(seg_all).to(torch.int16)
                    images = []
                    segs = []
                    
                    # [修改] 增加 keypoints 增强容器
                    keypoints_augmented = []
                    
                    for b in range(self.batch_size):
                        # [修改] 传入 keypoints
                        tmp = self.transforms(**{
                            'image': data_all[b], 
                            'segmentation': seg_all[b],
                            'keypoints': keypoints_batch[b] # 传入关键点
                        })
                        images.append(tmp['image'])
                        segs.append(tmp['segmentation'])
                        keypoints_augmented.append(tmp['keypoints']) # 接收增强后的关键点
                        
                    data_all = torch.stack(images)
                    if isinstance(segs[0], list):
                        seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                    else:
                        seg_all = torch.stack(segs)
                    del segs, images

            return {
                'data': data_all, 
                'target': seg_all, 
                'keys': selected_keys,
                'target_lmks': keypoints_augmented, # 新增输出
                'target_lmks_mask': np.stack(presence_masks_batch) # 新增输出
            }

        return {'data': data_all, 'target': seg_all, 'keys': selected_keys}


if __name__ == '__main__':
    folder = '/media/fabian/data/nnUNet_preprocessed/Dataset004_Hippocampus/2d'
    ds = nnUNetDataset(folder, None, 1000)  # this should not load the properties!
    dl = nnUNetDataLoader2D(ds, 366, (65, 65), (56, 40), 0.33, None, None)
    a = next(dl)
