import multiprocessing
import shutil
from multiprocessing import Pool
from batchgenerators.utilities.file_and_folder_operations import *
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw
from skimage import io
from acvl_utils.morphology.morphology_helper import generic_filter_components
from scipy.ndimage import binary_fill_holes

# 定义目标尺寸
target_shape = (852, 1136)

def is_valid_size(image_path, seg_path):
    image = io.imread(image_path)
    seg = io.imread(seg_path)
    return image.shape[:2] == target_shape and seg.shape[:2] == target_shape

def load_and_convert_case(input_image: str, input_seg: str, output_image: str, output_seg: str,
                          min_component_size: int = 50):
    print(f"Processing {input_image} and {input_seg}")

    # Load segmentation mask
    seg = io.imread(input_seg)
    print(f"Loaded segmentation mask shape: {seg.shape}")
    seg[seg == 255] = 1
    
    # Ensure seg is a 2D array
    if len(seg.shape) != 2:
        raise ValueError(f"Segmentation mask should be a 2D array, got shape {seg.shape}")

    # Load image
    image = io.imread(input_image)
    print(f"Loaded image shape: {image.shape}")
    
    # Convert RGB image to grayscale
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = image.sum(axis=2)
        print(f"Converted image to grayscale, new shape: {image.shape}")
    else:
        raise ValueError(f"Image should be a 3-channel RGB image, got shape {image.shape}")

    # Verify that the dimensions of image and seg match
    if image.shape[:2] != seg.shape:
        raise ValueError(f"Image and segmentation mask dimensions do not match. Image shape: {image.shape}, Segmentation shape: {seg.shape}")

    # Create a mask for fully white pixels
    mask = image == 255  # 检测灰度图像中的全白像素
    print(f"Mask shape after creating white pixel mask: {mask.shape}")

    # Apply morphological operations on the mask
    mask = generic_filter_components(mask, filter_fn=lambda ids, sizes: [i for j, i in enumerate(ids) if sizes[j] > min_component_size])
    print(f"Mask shape after filtering components: {mask.shape}")

    mask = binary_fill_holes(mask)
    print(f"Mask shape after filling holes: {mask.shape}")

    # Modify segmentation based on the mask
    seg[mask] = 0
    print(f"Final segmentation mask shape: {seg.shape}")

    # Save the processed segmentation mask
    io.imsave(output_seg, seg, check_contrast=False)

    # Copy the original image to the output location
    shutil.copy(input_image, output_image)


if __name__ == "__main__":
    source = '/data0/users/liuxiangdong/data/'
    dataset_name = 'Dataset110_AAVSegmentation'

    imagestr = join(nnUNet_raw, dataset_name, 'imagesTr')
    imagests = join(nnUNet_raw, dataset_name, 'imagesTs')
    labelstr = join(nnUNet_raw, dataset_name, 'labelsTr')
    labelsts = join(nnUNet_raw, dataset_name, 'labelsTs')
    maybe_mkdir_p(imagestr)
    maybe_mkdir_p(imagests)
    maybe_mkdir_p(labelstr)
    maybe_mkdir_p(labelsts)

    train_source = join(source, 'train')
    test_source = join(source, 'test')

    with multiprocessing.get_context("spawn").Pool(8) as p:
        r = []

        # Training set processing
        valid_ids = subfiles(join(train_source, 'output'), join=False, suffix='png')
        valid_ids = [v for v in valid_ids if is_valid_size(
            join(train_source, 'input', v),
            join(train_source, 'output', v)
        )]
        num_train = len(valid_ids)
        for v in valid_ids:
            r.append(
                p.starmap_async(
                    load_and_convert_case,
                    ((
                        join(train_source, 'input', v),
                        join(train_source, 'output', v),
                        join(imagestr, v[:-4] + '_0000.png'),
                        join(labelstr, v),
                        50
                    ),)
                )
            )

        # Test set processing
        valid_ids = subfiles(join(test_source, 'output'), join=False, suffix='png')
        valid_ids = [v for v in valid_ids if is_valid_size(
            join(test_source, 'input', v),
            join(test_source, 'output', v)
        )]
        for v in valid_ids:
            r.append(
                p.starmap_async(
                    load_and_convert_case,
                    ((
                        join(test_source, 'input', v),
                        join(test_source, 'output', v),
                        join(imagests, v[:-4] + '_0000.png'),
                        join(labelsts, v),
                        50
                    ),)
                )
            )

        _ = [i.get() for i in r]

    generate_dataset_json(join(nnUNet_raw, dataset_name), {0: 'R', 1: 'G', 2: 'B'}, {'background': 0, 'road': 1},
                          num_train, '.png', dataset_name=dataset_name)