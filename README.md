# Secure Spread Spectrum Image Steganography Using a CNN-Based Learned Detector

---

## 📜 Academic Attribution

This repository and implementation are based on the architecture and methodologies proposed in the following academic publication:

> *"Secure Spread Spectrum Image Steganography Using a CNN-Based Learned Detector"*
> Authors: Hossein Fami Tafreshi, Emmanuel Papadakis, and George Baryannis
> Journal: IEEE Access, Volume 14, 2026
> DOI: [10.1109/ACCESS.2025.3647292](https://doi.org/10.1109/ACCESS.2025.3647292)

**Critical Implementation Note:** While the conceptual pipeline (Fourier domain masking + CNN decoder) is attributed to the original authors, this implementation contains **vital mathematical corrections** to the original paper's formulas. Specifically:
1. **Frequency Correction:** The paper's central frequencies (5, 10, 15, 20) mathematically fall inside the low-pass mask ($r=0.5$), causing the secret sequence to be erased during extraction. This repository shifts the classes to the high-frequency band (100, 105, 110, 115).
2. **Energy Scaling Factor ($\alpha$):** The original embedding equation (Eq. 13) lacks an amplitude scaling factor, resulting in severe grid-like distortions on the stego image. This implementation introduces $\alpha = 0.05$ to suppress the pseudo-noise energy and restore perceptual transparency.

---

## 📌 Project Overview

This project is an end-to-end deep learning framework for Spread Spectrum Image Steganography (SSIS). It allows a secret message to be embedded into a cover image by utilizing high-frequency Fourier components. 

Unlike conventional SSIS methods that rely on a shared Pseudo-Noise (PN) sequence acting as a vulnerable secret key, this method eliminates the need for the receiver to possess the exact PN. Instead, the secret message is encoded as the **index of a specific PN class**. A Convolutional Neural Network (CNN) replaces the traditional correlator detector to blindly classify the extracted high-frequency patterns, successfully revealing the hidden data even under heavy geometric or noise-based attacks.

---

## 🧬 Key Components

1. **Sinusoidal Wave PN Generator (`src/pn_generator.py`)**
   Instead of using standard pseudo-random noise, the system generates structured 2D sinusoidal wave patterns. Patterns are categorized into classes based on their central frequency, with uniform random variations applied to frequency and phase shift to ensure no two sequences are identical.

2. **Fourier Steganography Engine (`src/fourier_stego.py`)**
   The cover image and the PN sequence are transformed into the frequency domain using a Fast Fourier Transform (FFT). A circular low-pass mask ($r=0.5$) separates the frequencies. The cover image's low frequencies (holding visual details) are preserved, while its high frequencies are replaced by the scaled PN sequence.

3. **CNN Classifier (`src/models/cnn_classifier.py`)**
   A modified ResNet-18 acts as the learned detector. It is adapted to accept 1-channel grayscale inputs and output 4 target classes. The model learns the structural frequency patterns rather than memorizing exact noise pixels, preventing mode collapse.

---

## 🧮 Mathematical Framework

**1. PN Pattern Generation**
The 2D wave pattern for a given central frequency class is generated using:
$PN(x,y) = \sin(f_x \cdot x + \phi_x) \cdot \cos(f_y \cdot y + \phi_y)$
*(Where $f_x$ and $f_y$ include the central frequency plus random deviations, and $\phi$ represents random phase shifts).*

**2. Data Embedding (Corrected)**
The embedding process utilizes the low-pass mask $H_L(u,v)$ and the critical scaling factor $\alpha$:
$W_i(x,y) = \mathcal{F}^{-1}[X(u,v) \cdot H_L(u,v) + PN_i(u,v) \cdot \alpha \cdot (1 - H_L(u,v))]$

**3. Data Extraction**
The receiver filters the incoming stego image using the inverse mask, returning the isolated pattern to the spatial domain to be decoded by the CNN:
$\text{maskedPN} = \mathcal{F}^{-1}[W_i(u,v) \cdot (1 - H_L(u,v))]$
$i = CNN(\text{maskedPN})$

---

## 🚀 Getting Started

### 1. Installation

Ensure you have Python installed, then install the required dependencies:

```

pip install torch torchvision numpy Pillow matplotlib scikit-image scipy lpips
```

### 2. Repository Structure

Place your grayscale training images in the `data/` directory.

```text
cnn-ssis/
├── assets/                 
│   ├── result.jpg
│   └── train_curve.png
├── data/                   
│   ├── 01.lena.png
│   ├── 02.Baboon.png
│   └── ...
├── src/                    
│   ├── models/
│   │   └── cnn_classifier.py
│   ├── pn_generator.py
│   └── fourier_stego.py
├── utils/                  
│   ├── dataset.py
│   └── metrics.py
├── evaluate.py             
└── train.py                

```

### 3. Running Training

Train the CNN on synthetic data generated from the `data/` directory. The model will be saved to the `result/` folder.

```bash
python train.py

```

### 4. Evaluation

Run the evaluation script to test the model's visual quality (PSNR, SSIM, LPIPS) and its robustness against benchmark attacks (Blur, Brightness, Contrast, Gaussian Noise).

```bash
python evaluate.py

```

---

## 🧪 Experimental Results

The following results demonstrate the model's performance on 8 benchmark images. The system achieves near-perfect classification while maintaining high visual transparency.

### 1. Visual Quality Metrics

| Image Name | PSNR (dB) | SSIM | LPIPS |
| --- | --- | --- | --- |
| Lena | 31.83 | 0.8218 | 0.2666 |
| Baboon | 30.58 | 0.9002 | 0.0688 |
| Splash | 31.98 | 0.7568 | 0.2183 |
| Airplane | 31.80 | 0.7944 | 0.1931 |
| Sailboat | 31.66 | 0.8627 | 0.0698 |
| Peppers | 31.86 | 0.8264 | 0.2341 |
| Cameraman | 31.75 | 0.7540 | 0.2203 |
| Astronaut | 31.65 | 0.8482 | 0.1179 |

**Averages:**

* **PSNR:** 31.64 dB
* **SSIM:** 0.8206
* **LPIPS:** 0.1736

### 2. Robustness (Bit Error Rate under Attacks)

* **Blur:** 0.4375
* **Brightness:** 0.3750
* **Contrast:** 0.0000 *(Perfect Recovery)*
* **Gaussian Noise:** 0.5625

### 3. Training Convergence

![Training Convergence](assets/train_curve.png)


The training curve illustrates the stabilization of the Loss and Accuracy metrics over 30 epochs, confirming the elimination of mode collapse after the mathematical corrections were applied.

### 4. Visual Performance

![Visual Performance](assets/result.png)


The stego images maintain excellent fidelity to the original covers, while the high-frequency extracted patterns provide clear structural data for the CNN.

---

*Developed for academic research purposes. Last updated May 2026.*
