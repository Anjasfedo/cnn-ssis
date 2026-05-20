import numpy as np
import torch
import lpips
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.ndimage import uniform_filter

loss_fn_vgg = lpips.LPIPS(net='vgg')

def calculate_metrics(cover, stego):
    psnr_val = peak_signal_noise_ratio(cover, stego, data_range=1.0)
    ssim_val = structural_similarity(cover, stego, data_range=1.0)
    cover_tensor = torch.tensor(cover, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    stego_tensor = torch.tensor(stego, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    cover_tensor = cover_tensor * 2.0 - 1.0
    stego_tensor = stego_tensor * 2.0 - 1.0
    lpips_val = loss_fn_vgg(cover_tensor, stego_tensor).item()
    return psnr_val, ssim_val, lpips_val

def apply_blur(image, filter_size=5):
    return uniform_filter(image, size=filter_size)

def apply_brightness(image, value=0.5):
    return np.clip(image + value, 0.0, 1.0)

def apply_contrast(image, value=0.5):
    mean = np.mean(image)
    return np.clip((image - mean) * (1.0 + value) + mean, 0.0, 1.0)

def apply_gaussian_noise(image, std_dev=0.05):
    noise = np.random.normal(0, std_dev, image.shape)
    return np.clip(image + noise, 0.0, 1.0)

def calculate_ber(true_class, pred_class):
    bit_diff = bin(true_class ^ pred_class).count('1')
    return bit_diff / 2.0