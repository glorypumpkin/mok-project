import numpy as np
import os
from typing import List, Optional, Tuple
from PIL import Image
import matplotlib.pyplot as plt
from mok.preprocessing.utils_image import (
    pillow_image_to_bytes,
    numpy_image_to_pillow,
)


class DPSVDAnonymizer:
    """
    Differentially Private SVD-based image anonymizer (DP-SVD)
    inspired by DP-Shield (Fan et al., 2022).

    Args:
        epsilon (float): Privacy parameter (smaller = stronger noise).
        n_singular_values (int): Number of singular values to perturb.
        image_size (tuple): (width, height) of each input image.
    """

    def __init__(
        self,
        epsilon: float = 0.1,
        n_singular_values: int = 6,
        image_size: Tuple[int, int] = (100, 100),
    ) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        if n_singular_values <= 0:
            raise ValueError("n_singular_values must be > 0")

        self.epsilon = float(epsilon)
        self.n_singular_values = int(n_singular_values)
        self.image_size = image_size

    # ------------------------------------------------------------------
    # CORE DP-SVD MECHANISM
    # ------------------------------------------------------------------

    def _dp_svd_one(self, img: np.ndarray) -> np.ndarray:
        """Apply DP-SVD to a single grayscale image in [0, 1]."""
        m, n = img.shape
        U, S, Vt = np.linalg.svd(img, full_matrices=False)

        # keep top-k singular values
        k = min(self.n_singular_values, len(S))
        U_k = U[:, :k]
        Vt_k = Vt[:k, :]
        S_k = S[:k]

        # add Laplace noise to singular values
        scale = 1.0 / self.epsilon
        noise = np.random.laplace(0, scale, k)
        S_noisy = np.clip(S_k + noise, 0, None)

        # reconstruct obfuscated image
        recon = (U_k * S_noisy) @ Vt_k

        # normalize to [0, 1]
        recon -= recon.min()
        recon /= recon.max() + 1e-8
        return np.clip(recon, 0, 1)

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def anonymize_images(
        self, flattened_images: np.ndarray
    ) -> np.ndarray:
        """
        Apply DP-SVD anonymization to a stack of flattened grayscale images.

        Args:
            flattened_images (np.ndarray): Shape (num_images, n_pixels)

        Returns:
            np.ndarray: Anonymized (flattened) images.
        """
        n_images, n_pixels = flattened_images.shape
        width, height = self.image_size

        anonymized = np.zeros_like(flattened_images, dtype=np.float32)
        for idx in range(n_images):
            img = flattened_images[idx].reshape(height, width)
            dp_img = self._dp_svd_one(img)
            anonymized[idx] = dp_img.flatten()
        return anonymized

    # ------------------------------------------------------------------
    # RECONSTRUCTION AND VISUALIZATION HELPERS
    # ------------------------------------------------------------------

    def reconstruct_and_save(
        self,
        anonymized_images: np.ndarray,
        output_folder: str,
        subject: str,
        show_plot: bool = False,
    ) -> None:
        """
        Save reconstructed anonymized images to disk (for inspection).
        """
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        width, height = self.image_size
        n_images = anonymized_images.shape[0]

        for i in range(n_images):
            img_arr = anonymized_images[i].reshape(height, width)
            pil_img = numpy_image_to_pillow(img_arr)
            filename = f"{subject}_{i+1}.png"
            pil_img.save(os.path.join(output_folder, filename))
        print(f"Saved {n_images} DP-SVD images for subject {subject} -> {output_folder}")

        if show_plot:
            plt.figure(figsize=(10, 4))
            for i in range(min(n_images, 5)):
                plt.subplot(1, 5, i + 1)
                plt.imshow(anonymized_images[i].reshape(height, width), cmap="gray")
                plt.axis("off")
            plt.show()

    def reconstruct_to_base64(
        self,
        anonymized_images: np.ndarray,
        target_image_size: Tuple[int, int],
    ) -> List[Optional[str]]:
        """
        Convert anonymized image arrays to Base64-encoded PNGs.
        """
        width, height = target_image_size
        results = []
        for recon_flat in anonymized_images:
            try:
                pil_img = numpy_image_to_pillow(recon_flat.reshape(height, width))
                b64_img = pillow_image_to_bytes(pil_img)
                results.append(b64_img)
            except Exception as e:
                print(f"Conversion error: {e}")
                results.append(None)
        return results