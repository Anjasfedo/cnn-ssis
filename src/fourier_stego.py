import numpy as np

class FourierStego:
    def __init__(self, image_size=256, mask_ratio=0.5, alpha=0.05):
        self.size = image_size
        self.alpha = alpha
        u_coord = np.arange(self.size)
        v_coord = np.arange(self.size)
        U_grid, V_grid = np.meshgrid(u_coord, v_coord)
        center = self.size / 2
        distance = np.sqrt((U_grid - center)**2 + (V_grid - center)**2)
        self.H_L = np.where(distance <= mask_ratio * self.size, 1.0, 0.0)
        self.H_H = 1.0 - self.H_L

    def embed(self, cover, pn):
        X_freq = np.fft.fftshift(np.fft.fft2(cover))
        PN_freq = np.fft.fftshift(np.fft.fft2(pn))
        W_freq = (X_freq * self.H_L) + (PN_freq * self.alpha * self.H_H)
        W_freq_unshifted = np.fft.ifftshift(W_freq)
        return np.real(np.fft.ifft2(W_freq_unshifted))

    def extract(self, stego):
        W_freq = np.fft.fftshift(np.fft.fft2(stego))
        extracted_freq = W_freq * self.H_H
        extracted_unshifted = np.fft.ifftshift(extracted_freq)
        return np.real(np.fft.ifft2(extracted_unshifted))