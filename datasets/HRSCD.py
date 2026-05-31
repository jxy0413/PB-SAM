import os
import cv2
import numpy as np
import torch
from skimage import io
from torch.utils import data
import utils.transform as transform
from torchvision.transforms import functional as F

MEAN_A = np.array([110.0, 110.0, 110.0])
STD_A  = np.array([50.0,  50.0,  50.0])
MEAN_B = np.array([110.0, 110.0, 110.0])
STD_B  = np.array([50.0,  50.0,  50.0])

num_classes = 6
HRSCD_COLORMAP = [
    [0,   0,   0],       # 0: no information
    [255, 0,   0],       # 1: artificial surfaces
    [0,   255, 0],       # 2: agricultural areas
    [0,   128, 0],       # 3: forests
    [0,   0,   255],     # 4: wetlands
    [0,   255, 255],     # 5: water
]
HRSCD_CLASSES = [
    'no information',
    'artificial surfaces',
    'agricultural areas',
    'forests',
    'wetlands',
    'water',
]

root = 'datasets/HRSCD_256/'


def Index2Color(pred):
    colormap = np.asarray(HRSCD_COLORMAP, dtype='uint8')
    x = np.asarray(pred, dtype='int32')
    return colormap[x, :]


def normalize_image(im, time='A'):
    assert time in ['A', 'B']
    if time == 'A':
        im = (im - MEAN_A) / STD_A
    else:
        im = (im - MEAN_B) / STD_B
    return im


def generate_boundary_gt(label, kernel_size=3):
    label_uint8 = label.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    dilated = cv2.dilate(label_uint8, kernel, iterations=1)
    eroded  = cv2.erode(label_uint8, kernel, iterations=1)
    boundary = ((dilated - eroded) > 0).astype(np.float32)
    return boundary


def generate_change_boundary_gt(label_A, label_B, kernel_size=3):
    change_mask = ((label_A > 0) | (label_B > 0)).astype(np.float32)
    bd_A = generate_boundary_gt(label_A, kernel_size)
    bd_B = generate_boundary_gt(label_B, kernel_size)
    change_bd = generate_boundary_gt(change_mask.astype(np.uint8), kernel_size)
    boundary = np.clip(bd_A + bd_B + change_bd, 0, 1).astype(np.float32)
    return change_mask, boundary


def read_list(mode):
    list_path = os.path.join(root, 'list', f'{mode}.txt')
    with open(list_path, 'r') as f:
        ids = [line.strip() for line in f if line.strip()]
    return ids


def read_RSimages(mode):
    ids = read_list(mode)
    img_A_dir = os.path.join(root, 'A')
    img_B_dir = os.path.join(root, 'B')
    label_A_dir = os.path.join(root, 'label1')
    label_B_dir = os.path.join(root, 'label2')

    imgs_list_A, imgs_list_B, labels_A, labels_B = [], [], [], []
    for idx, img_id in enumerate(ids):
        fname = img_id + '.png'
        img_A_path = os.path.join(img_A_dir, fname)
        img_B_path = os.path.join(img_B_dir, fname)
        label_A_path = os.path.join(label_A_dir, fname)
        label_B_path = os.path.join(label_B_dir, fname)

        if not os.path.exists(img_A_path):
            continue

        imgs_list_A.append(img_A_path)
        imgs_list_B.append(img_B_path)

        label_A = io.imread(label_A_path)
        label_B = io.imread(label_B_path)

        if label_A.ndim == 3:
            label_A = label_A[:, :, 0]
        if label_B.ndim == 3:
            label_B = label_B[:, :, 0]

        label_A = label_A * (label_A < num_classes)
        label_B = label_B * (label_B < num_classes)

        labels_A.append(label_A.astype(np.int64))
        labels_B.append(label_B.astype(np.int64))

        if idx % 2000 == 0:
            print(f'{idx}/{len(ids)} images loaded.')

    print(f'{len(imgs_list_A)} {mode} images loaded.')
    return imgs_list_A, imgs_list_B, labels_A, labels_B


class Data(data.Dataset):
    def __init__(self, mode, random_flip=False):
        self.random_flip = random_flip
        self.imgs_list_A, self.imgs_list_B, self.labels_A, self.labels_B = read_RSimages(mode)

    def get_mask_name(self, idx):
        mask_name = os.path.split(self.imgs_list_A[idx])[-1]
        return mask_name

    def __getitem__(self, idx):
        img_A = io.imread(self.imgs_list_A[idx])
        img_A = normalize_image(img_A.astype(np.float64), 'A')
        img_B = io.imread(self.imgs_list_B[idx])
        img_B = normalize_image(img_B.astype(np.float64), 'B')
        label_A = self.labels_A[idx]
        label_B = self.labels_B[idx]

        if self.random_flip:
            img_A, img_B, label_A, label_B = transform.rand_rot90_flip_SCD(
                img_A, img_B, label_A, label_B
            )

        change_mask, boundary = generate_change_boundary_gt(label_A, label_B)

        return (F.to_tensor(img_A), F.to_tensor(img_B),
                torch.from_numpy(label_A.copy()), torch.from_numpy(label_B.copy()),
                torch.from_numpy(change_mask), torch.from_numpy(boundary))

    def __len__(self):
        return len(self.imgs_list_A)


class Data_test(data.Dataset):
    def __init__(self, mode='test'):
        ids = read_list(mode)
        self.imgs_A = []
        self.imgs_B = []
        self.mask_name_list = []

        img_A_dir = os.path.join(root, 'A')
        img_B_dir = os.path.join(root, 'B')

        for img_id in ids:
            fname = img_id + '.png'
            a_path = os.path.join(img_A_dir, fname)
            b_path = os.path.join(img_B_dir, fname)
            if os.path.exists(a_path):
                self.imgs_A.append(io.imread(a_path))
                self.imgs_B.append(io.imread(b_path))
                self.mask_name_list.append(fname)

        self.len = len(self.imgs_A)
        _, _, self.labels_A, self.labels_B = read_RSimages('val')

    def get_mask_name(self, idx):
        return self.mask_name_list[idx]

    def __getitem__(self, idx):
        img_A = normalize_image(self.imgs_A[idx].astype(np.float64), 'A')
        img_B = normalize_image(self.imgs_B[idx].astype(np.float64), 'B')
        label_A = self.labels_A[idx]
        label_B = self.labels_B[idx]
        return F.to_tensor(img_A), F.to_tensor(img_B), torch.from_numpy(label_A), torch.from_numpy(label_B)

    def __len__(self):
        return self.len
