import os
import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.transform import resize
from torch.utils.data import DataLoader
from src.pn_generator import PNGenerator
from src.fourier_stego import FourierStego
from src.models.cnn_classifier import CNNClassifier
from utils.dataset import StegoDataset

def load_images_from_folder(folder_path, image_size=256):
    covers = []
    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        try:
            img = Image.open(img_path).convert('RGB')
            img_gray = rgb2gray(np.array(img))
            img_resized = resize(img_gray, (image_size, image_size))
            covers.append(img_resized)
        except Exception:
            pass
    return covers

def main():
    os.makedirs('result', exist_ok=True)
    
    data_folder = 'data'
    covers = load_images_from_folder(data_folder)
    
    pn_gen = PNGenerator(image_size=256, delta_f=1.5)
    stego_engine = FourierStego(image_size=256, mask_ratio=0.5, alpha=0.05)
    
    dataset = StegoDataset(covers, pn_gen, stego_engine, samples_per_cover=20)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    cnn = CNNClassifier()
    cnn.train_model(dataloader, epochs=30)
    
    model_path = os.path.join('result', 'stego_cnn_model.pth')
    cnn.save(model_path)
    print(f"Pelatihan selesai. Model disimpan di {model_path}")

if __name__ == "__main__":
    main()