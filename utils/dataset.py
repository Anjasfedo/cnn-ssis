import numpy as np
import torch
from torch.utils.data import Dataset
from skimage.transform import resize

class StegoDataset(Dataset):
    def __init__(self, covers, pn_gen, stego_engine, samples_per_cover=20):
        self.data = []
        self.labels = []
        self.classes = {0: 100, 1: 105, 2: 110, 3: 115}
        
        for cover in covers:
            for label, freq in self.classes.items():
                for _ in range(samples_per_cover):
                    pn = pn_gen.generate(freq)
                    stego = stego_engine.embed(cover, pn)
                    extracted = stego_engine.extract(stego)
                    extracted_resized = resize(extracted, (128, 128))
                    self.data.append(extracted_resized)
                    self.labels.append(label)
                    
        self.data = np.array(self.data, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)
        self.data = np.expand_dims(self.data, axis=1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx])