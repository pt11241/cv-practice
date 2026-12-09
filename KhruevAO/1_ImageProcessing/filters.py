import numpy as np
from abc import ABC, abstractmethod


class ImageFilter(ABC):
    @staticmethod
    def get_filter(filter_name, **kwargs):
        filters = {
            'resize': Resize,
            'grayscale': Grayscale,
            'antique': Antique,
            'fade': Fade,
            'infrared': Infrared,
            'matte': Matte,
            'noise': Noise,
            'neon': Neon
        }
        if filter_name not in filters:
            raise ValueError(f"Filter '{filter_name}' not found.")
        return filters[filter_name](**kwargs)

    @abstractmethod
    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        pass


class Resize(ImageFilter):
    def __init__(self, width=800, height=600):
        self.width = int(width)
        self.height = int(height)

    def apply_filter(self, image):
        h, w, c = image.shape
        print(h, w)
        x_ratio = w / self.width
        y_ratio = h / self.height
        
        x_idx = (np.arange(self.width) * x_ratio).astype(int)
        y_idx = (np.arange(self.height) * y_ratio).astype(int)
        
        return image[np.ix_(y_idx, x_idx)]


class Grayscale(ImageFilter):
    def apply_filter(self, image):
        weights = np.array([0.114, 0.587, 0.299])
        gray = np.dot(image[..., :3], weights).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)


class Antique(ImageFilter):
    def apply_filter(self, image):
        matrix = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ])
        sepia = np.dot(image, matrix.T)
        return np.clip(sepia, 0, 255).astype(np.uint8)


class Fade(ImageFilter):
    def __init__(self, fade_factor=0.6):
        self.fade_factor = float(fade_factor)

    def apply_filter(self, image):
        weights = np.array([0.114, 0.587, 0.299])
        gray_1d = np.dot(image, weights)
        gray_3d = np.stack([gray_1d] * 3, axis=-1)
        
        faded = image * (1 - self.fade_factor) + gray_3d * self.fade_factor
        return np.clip(faded, 0, 255).astype(np.uint8)



class Infrared(ImageFilter):

  def __init__(self, strength: float = 0.85, noise: float = 8.0):
    self.strength = np.clip(strength, 0.0, 1.0)
    self.noise = noise

  def apply_filter(self, image: np.ndarray):
    img = image.astype(np.float32)

    blue, green, red = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    foliage_mask = np.maximum(0.0, green - np.maximum(red, blue) * 0.85)

    ir_red = red * 0.4 + green * 0.9 + foliage_mask * 0.8
    ir_green = blue * 0.55 + red * 0.15 - foliage_mask * 0.3
    ir_blue = blue * 0.95 + foliage_mask * 0.4

    new_blue = (1 - self.strength) * blue + self.strength * ir_blue
    new_green = (1 - self.strength) * green + self.strength * ir_green
    new_red = (1 - self.strength) * red + self.strength * ir_red

    out = np.stack([new_blue, new_green, new_red], axis=2)

    if self.noise > 0:
      grain = np.random.normal(0, self.noise, (out.shape[0], out.shape[1], 1))
      out += grain

    return np.clip(out, 0, 255).astype(np.uint8)


class Matte(ImageFilter):
    def apply_filter(self, image):
        h, w = image.shape[:2]
        Y, X = np.ogrid[:h, :w]
        center_y, center_x = h / 2, w / 2
        
        dist = ((X - center_x) ** 2) / (w / 2) ** 2 + ((Y - center_y) ** 2) / (h / 2) ** 2
        
        mask = np.clip(dist, 0, 1)
        mask_3d = np.stack([mask] * 3, axis=-1)
        
        white = np.ones_like(image) * 255
        matted = image * (1 - mask_3d) + white * mask_3d
        return matted.astype(np.uint8)




class Noise(ImageFilter):
    def __init__(self, noise: float = 0.2, scratch_density: float = 0.03, seed: int = 40):
        self.noise = noise
        self.scratch_density = scratch_density
        self.seed = seed

    @staticmethod
    def _draw_line(field: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                   value: float, thickness: int) -> None:
        n = max(abs(x2 - x1), abs(y2 - y1), 1)
        xs = np.linspace(x1, x2, n).round().astype(np.int32)
        ys = np.linspace(y1, y2, n).round().astype(np.int32)
        h, w = field.shape
        for dx in range(thickness):
            xr = np.clip(xs + dx, 0, w - 1)
            yr = np.clip(ys, 0, h - 1)
            field[yr, xr] = np.maximum(field[yr, xr], value)

    @staticmethod
    def _blur3x3(image: np.ndarray, iterations: int) -> np.ndarray:
        result = image.astype(np.float32)
        for _ in range(iterations):
            p = np.pad(result, 1, mode="edge")
            result = (
                p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
                p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
                p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
            ) / 9.0
        return result

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        rng = np.random.default_rng(self.seed)

        grain = rng.normal(0.0, 255.0 * self.noise * 0.18, size=(h, w, 1))

        stripe_field = np.zeros((h, w), dtype=np.float32)
        num_scratches = int(w * self.scratch_density * 0.5)

        for _ in range(num_scratches):
            x1 = rng.integers(0, w)
            y1 = rng.integers(0, h)
            length = rng.integers(int(h * 0.05), int(h * 0.40))
            angle = rng.uniform(-5, 5) * np.pi / 180.0
            x2 = int(x1 + length * np.sin(angle))
            y2 = int(y1 + length * np.cos(angle))

            thickness = int(rng.choice([1, 1, 1, 2]))
            intensity = float(rng.uniform(0.20, 0.45))

            self._draw_line(stripe_field, x1, y1, x2, y2, intensity, thickness)

        stripe_field = self._blur3x3(stripe_field, iterations=3)

        specks = (rng.random((h, w)) < (self.scratch_density * 0.04)).astype(np.float32)
        specks *= 0.4

        scratch = np.clip(stripe_field + specks, 0.0, 1.0)[..., None]
        scratch_value = rng.uniform(0.60, 0.85, size=(h, w, 1))

        result = (image.astype(np.float32) + grain + scratch * (255.0 * scratch_value - image.astype(np.float32)))

        result = np.clip(result, 0, 255).astype(np.uint8)

        sepia = Antique().apply_filter(result)

        strength = 0.6
        final_result = result.astype(np.float32) * (1.0 - strength) + sepia * strength

        return np.clip(final_result, 0, 255).astype(np.uint8)


class Neon(ImageFilter):
    def apply_filter(self, image):

        neon_gain = 50.2
        neon_brightness = 0.6
        neon_brightness_width = 10

        color_param = (255, 0, 139)
        cb, cg, cr = map(float, color_param)

        if neon_gain <= 0:
            raise ValueError(f"neon_gain должен быть > 0, получено: {neon_gain}")
        if neon_brightness < 0:
            raise ValueError(f"neon_brightness должен быть >= 0, получено: {neon_brightness}")
        if neon_brightness_width < 1:
            raise ValueError(f"neon_brightness_width должен быть >= 1, получено: {neon_brightness_width}")

        img = image.astype(np.float32)
        h, w = img.shape[:2]
        
        gray_img = Grayscale().apply_filter(img)
        gray = gray_img[..., 0].astype(np.float32)

        Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        Ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

        pad = np.pad(gray, 1, mode="edge")
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)

        for dy in range(3):
            for dx in range(3):
                gx += Kx[dy, dx] * pad[dy:dy+h, dx:dx+w]
                gy += Ky[dy, dx] * pad[dy:dy+h, dx:dx+w]
        
        magnitude = np.sqrt(gx * gx + gy * gy)
        
        mask = (magnitude > neon_gain).astype(np.float32)


        sigma = max(1.0, float(neon_brightness_width))
        neon_brightness_mask = mask * 0.4
        current = mask
        radius = max(1, int(sigma * 3))

        for r in range(1, radius + 1):
            current_dilated = current.copy()
            current_dilated[1:, :] = np.maximum(current_dilated[1:, :], current[:-1, :])
            current_dilated[:-1, :] = np.maximum(current_dilated[:-1, :], current[1:, :])
            current_dilated[:, 1:] = np.maximum(current_dilated[:, 1:], current[:, :-1])
            current_dilated[:, :-1] = np.maximum(current_dilated[:, :-1], current[:, 1:])
            current = current_dilated

            weight = np.exp(-(r * r) / (2 * sigma * sigma)) * 0.4
            neon_brightness_mask = np.maximum(neon_brightness_mask, current * weight)


        edges = np.zeros_like(img)
        edges[..., 0] = mask * cb
        edges[..., 1] = mask * cg
        edges[..., 2] = mask * cr

        neon_layer = np.zeros_like(img)
        neon_layer[..., 0] = neon_brightness_mask * cb
        neon_layer[..., 1] = neon_brightness_mask * cg
        neon_layer[..., 2] = neon_brightness_mask * cr

        out = img * 0.25 + edges + neon_layer * neon_brightness

        return np.clip(out, 0, 255).astype(np.uint8)

