import os
import torch
import numpy as np
from torch.utils.data import Dataset
from spectral import open_image
from PIL import Image
from visiual import plot_spectrum
class HSIRGBDataset(Dataset):
    def __init__(self, root_dir, target_size=(64, 64)):
        self.samples = []
        self.target_size = target_size
        for name in sorted(os.listdir(root_dir)):
            folder = os.path.join(root_dir, name)
            hdr_path = os.path.join(folder, "hsi.hdr")
            rgb_path = os.path.join(folder, "rgb.jpg")
            label_path = os.path.join(folder, "label.txt")
            if os.path.exists(hdr_path) and os.path.exists(rgb_path):
                label = float(open(label_path).read().strip())
                self.samples.append((hdr_path, rgb_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hdr_path, rgb_path, label = self.samples[idx]
        # 第一步肯定是要读取高光谱的数据hsi
        cube = open_image(hdr_path).load().astype(np.float32)  # (H, W, B)
        H, W, B = cube.shape
        # 前置步骤，筛选高光谱的 ROI 区域，就是光谱图像中的菜籽的那个区域，排除背景 [这里暂时不考虑]
        # 然后呢再平均求一下这张图像的整体高光谱数据，因为现在的cube还是逐像素的光谱数据，还不能直接使用。对每个波段取内像素的平均值，得到单一曲线。
        # 每个样品就对应一条代表性的光谱曲线（一个样本光谱向量）。
        # 参考 Deep learning-based fusion of color and spectral features from hyperspectral imaging for the origin identification of Salvia miltiorrhiza
        # 实际上我们还需要进行光谱的区域筛选的，因为有些背景会影响
        sample_spectrum = cube.reshape(-1, B).mean(axis=0)
        # plot_spectrum(sample_spectrum,900, 1700)
        # print(sample_spectrum.shape)  # 好，确实是 (512,)
        hsi = torch.tensor(sample_spectrum, dtype=torch.float32)

        # 读取RGB
        rgb = Image.open(rgb_path).convert("RGB").resize(self.target_size)
        rgb = np.array(rgb).astype(np.float32) / 255.0
        rgb = np.transpose(rgb, (2, 0, 1))  # (3, H, W)
        rgb = torch.tensor(rgb, dtype=torch.float32)

        return hsi, rgb, torch.tensor([label], dtype=torch.float32)
        # 让模型根据自己的hsi和rgb的知识去推断新的rgb的图像的含油量