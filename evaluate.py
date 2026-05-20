import os
import random
import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2gray
from skimage.transform import resize
from src.pn_generator import PNGenerator
from src.fourier_stego import FourierStego
from src.models.cnn_classifier import CNNClassifier
from utils.metrics import calculate_metrics, apply_blur, apply_brightness, apply_contrast, apply_gaussian_noise, calculate_ber

def main():
    cnn = CNNClassifier()
    model_path = os.path.join('result', 'stego_cnn_model.pth')
    cnn.load(model_path)
    
    pn_gen = PNGenerator(image_size=256, delta_f=1.5)
    stego_engine = FourierStego(image_size=256, mask_ratio=0.5, alpha=0.05)
    
    data_folder = 'data'
    class_frequencies = {0: 100, 1: 105, 2: 110, 3: 115}
    
    psnr_list, ssim_list, lpips_list = [], [], []
    ber_blur, ber_brightness, ber_contrast, ber_gaussian = [], [], [], []
    
    for filename in os.listdir(data_folder):
        img_path = os.path.join(data_folder, filename)
        try:
            img = Image.open(img_path).convert('RGB')
            img_gray = rgb2gray(np.array(img))
            test_cover = resize(img_gray, (256, 256))
            
            kelas_asli = random.randint(0, 3)
            test_freq = class_frequencies[kelas_asli]
            test_pn = pn_gen.generate(test_freq)
            
            test_stego = stego_engine.embed(test_cover, test_pn)
            psnr_val, ssim_val, lpips_val = calculate_metrics(test_cover, test_stego)
            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)
            lpips_list.append(lpips_val)
            
            attacks = [
                (apply_blur(test_stego), ber_blur),
                (apply_brightness(test_stego), ber_brightness),
                (apply_contrast(test_stego), ber_contrast),
                (apply_gaussian_noise(test_stego), ber_gaussian)
            ]
            
            for attacked_img, ber_list in attacks:
                test_extracted = stego_engine.extract(attacked_img)
                test_extracted_resized = resize(test_extracted, (128, 128))
                test_tensor = torch.tensor(test_extracted_resized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                pred_idx, _ = cnn.predict(test_tensor)
                ber = calculate_ber(kelas_asli, pred_idx)
                ber_list.append(ber)
        except Exception:
            pass

    print(f"Rata-rata PSNR  : {np.mean(psnr_list):.2f} dB")
    print(f"Rata-rata SSIM  : {np.mean(ssim_list):.4f}")
    print(f"Rata-rata LPIPS : {np.mean(lpips_list):.4f}")
    print(f"Blur BER        : {np.mean(ber_blur):.4f}")
    print(f"Brightness BER  : {np.mean(ber_brightness):.4f}")
    print(f"Contrast BER    : {np.mean(ber_contrast):.4f}")
    print(f"Gaussian BER    : {np.mean(ber_gaussian):.4f}")

if __name__ == "__main__":
    main()