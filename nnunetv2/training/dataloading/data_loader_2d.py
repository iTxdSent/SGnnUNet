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
        
        # 初始化关键点容器
        keypoints_batch = []
        presence_masks_batch = []

        for j, current_key in enumerate(selected_keys):
            force_fg = self.get_do_oversample(j)
            
            # load_case
            data, seg, properties, lmks = self._data.load_case(current_key)
            
            # 获取掩码
            mask = properties.get('shape_present_mask', np.ones(2, dtype=np.float32))
            presence_masks_batch.append(mask)
            
            case_properties.append(properties)

            # Class / Region selection (保持原逻辑)
            if not force_fg:
                if self.has_ignore:
                    selected_class_or_region = self.annotated_classes_key if (
                            len(properties['class_locations'][self.annotated_classes_key]) > 0) else None
                else:
                    selected_class_or_region = None
            else:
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

            # Slicing
            data = data[:, selected_slice]
            seg = seg[:, selected_slice]

            # Class locations
            class_locations = {
                selected_class_or_region: properties['class_locations'][selected_class_or_region][properties['class_locations'][selected_class_or_region][:, 1] == selected_slice][:, (0, 2, 3)]
            } if (selected_class_or_region is not None) else None

            # BBox & Crop
            shape = data.shape[1:]
            dim = len(shape)
            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg if selected_class_or_region is not None else False,
                                               class_locations, overwrite_class=selected_class_or_region)

            valid_bbox_lbs = [max(0, bbox_lbs[i]) for i in range(dim)]
            valid_bbox_ubs = [min(shape[i], bbox_ubs[i]) for i in range(dim)]

            this_slice = tuple([slice(0, data.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            data = data[this_slice]
            
            this_slice = tuple([slice(0, seg.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            seg = seg[this_slice]

            # Padding
            padding = [(-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0)) for i in range(dim)]
            data_all[j] = np.pad(data, ((0, 0), *padding), 'constant', constant_values=0)
            seg_all[j] = np.pad(seg, ((0, 0), *padding), 'constant', constant_values=-1)
            
            # 处理关键点裁剪
            lmks_cropped = lmks.copy()
            lmks_flat = lmks_cropped.reshape(-1, 2)
            lmks_flat[:, 0] -= bbox_lbs[0]
            lmks_flat[:, 1] -= bbox_lbs[1]
            keypoints_batch.append(lmks_flat)

        if self.transforms is not None:
            # [修正] 直接传递整个 Batch，不要循环
            # batchgenerators 会自动处理 Batch 维度
            # 输入: data_all shape (Batch, Channels, H, W)
            # 输入: keypoints_batch 是 list of arrays (长度=Batch)
            
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    tmp = self.transforms(**{
                        'image': data_all, 
                        'segmentation': seg_all,
                        'keypoints': keypoints_batch
                    })
                    
            # 提取结果
            # 注意: 这里 tmp['data'] 和 tmp['target'] 已经是 Tensor 了 (因为 NumpyToTensor)
            # 但 keypoints 仍然是 List of Numpy Arrays (因为 NumpyToTensor 不处理 keypoints)
            
            return {
                'data': tmp['data'], 
                'target': tmp['target'], 
                'keys': selected_keys,
                'target_lmks': tmp['keypoints'],
                'target_lmks_mask': np.stack(presence_masks_batch)
            }

        return {'data': data_all, 'target': seg_all, 'keys': selected_keys}


if __name__ == '__main__':
    folder = '/media/fabian/data/nnUNet_preprocessed/Dataset004_Hippocampus/2d'
    ds = nnUNetDataset(folder, None, 1000)  # this should not load the properties!
    dl = nnUNetDataLoader2D(ds, 366, (65, 65), (56, 40), 0.33, None, None)
    a = next(dl)
