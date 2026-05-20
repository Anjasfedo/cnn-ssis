import numpy as np

class PNGenerator:
    def __init__(self, image_size=256, delta_f=1.5):
        self.size = image_size
        self.delta_f = delta_f
        x = np.linspace(0, 2 * np.pi, self.size)
        y = np.linspace(0, 2 * np.pi, self.size)
        self.X, self.Y = np.meshgrid(x, y)

    def generate(self, central_freq):
        fx = central_freq + np.random.uniform(-self.delta_f, self.delta_f)
        fy = central_freq + np.random.uniform(-self.delta_f, self.delta_f)
        phi_x = np.random.uniform(0, 2 * np.pi)
        phi_y = np.random.uniform(0, 2 * np.pi)
        return np.sin(fx * self.X + phi_x) * np.cos(fy * self.Y + phi_y)