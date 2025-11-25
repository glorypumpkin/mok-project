import numpy as np
import os
import random
from typing import List, Optional, Tuple
from PIL import Image
import matplotlib.pyplot as plt
from mok.preprocessing.utils_image import (
    pillow_image_to_bytes,
    numpy_image_to_pillow,
)


class KSamePixelAnonymizer:
    """
    K-Same-Pixel anonymization technique.
    
    For each image, creates a group of k images (the image itself plus k-1 randomly 
    selected others) and replaces the original with the mean face of the group.
    This provides k-anonymity at the pixel level.
    
    Args:
        k (int): The anonymity parameter - group size for k-anonymity.
        image_size (tuple): (width, height) of each input image.
    """
    
    def __init__(self, k: int = 3, image_size: Tuple[int, int] = (100, 100)) -> None:
        if k <= 0:
            raise ValueError("k must be > 0")
        self.k = int(k)
        self.image_size = image_size
    
    # ------------------------------------------------------------------
    # CORE K-SAME-PIXEL MECHANISM
    # ------------------------------------------------------------------
    
    def anonymize_images(self, flattened_images: np.ndarray) -> np.ndarray:
        """
        Apply k-same-pixel anonymization to a stack of flattened grayscale images.
        
        Args:
            flattened_images (np.ndarray): Shape (num_images, n_pixels)
        
        Returns:
            np.ndarray: Anonymized (flattened) images.
        """
        anonymized = []
        n_images = len(flattened_images)
        
        for i in range(n_images):
            base_img = flattened_images[i]
            indices = list(range(n_images))
            indices.remove(i)
            
            # Select k-1 other images to group with the current image
            if len(indices) >= self.k - 1:
                chosen_idx = random.sample(indices, self.k - 1)
            else:
                # If fewer than k-1 other images, repeat indices to reach k-1
                chosen_idx = (indices * ((self.k - 1) // len(indices) + 1))[: self.k - 1]
            
            # Create group and compute mean
            group = [base_img] + [flattened_images[j] for j in chosen_idx]
            mean_face = np.mean(group, axis=0).astype(np.float32)
            anonymized.append(mean_face)
        
        return np.array(anonymized, dtype=np.float32)
    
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
        print(f"Saved {n_images} K-Same-Pixel images for subject {subject} -> {output_folder}")
        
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


# ------------------------------------------------------------------
# LEGACY UTILITY FUNCTIONS (for backward compatibility)
# ------------------------------------------------------------------

def k_same_pixel_individual(images: np.ndarray, k: int = 3):
    """
    Legacy function for backward compatibility.
    Apply k-same-pixel anonymization to images.
    """
    anonymizer = KSamePixelAnonymizer(k=k)
    anonymized = anonymizer.anonymize_images(images)
    return [(img, i) for i, img in enumerate(anonymized)]


def save_images(images, output_folder):
    """
    Legacy function for backward compatibility.
    Save images to output folder.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    for img, subject_id in images:
        save_path = os.path.join(output_folder, f"subject{subject_id}.png")
        Image.fromarray((img * 255).astype(np.uint8)).save(save_path)


def load_images_by_subject(folder, image_size=(100, 100)):
    """
    Legacy function for backward compatibility.
    Load images from folder organized by subject.
    """
    from collections import defaultdict
    subject_dict = defaultdict(list)
    print(f"Reading images from : {folder}")
    for filename in os.listdir(folder):
        if filename.endswith(('.gif', '.pgm', '.png')):
            img_path = os.path.join(folder, filename)
            try:
                with Image.open(img_path) as img:
                    img = img.convert("L")
                    img = img.resize(image_size)
                    img_np = np.array(img)
                    subject_id = filename.split(".")[0].split("subject")[1]
                    subject_dict[subject_id].append((img_np, filename))
            except Exception as e:
                print(f"⚠️ Error reading {filename} : {e}")
    return subject_dict


def show_comparison(original_images, individual_anonymized, output_folder: str, nb=5):
    """
    Legacy function for backward compatibility.
    Display comparison between original and anonymized images.
    """
    nb = min(nb, len(original_images))
    fig, axes = plt.subplots(nb, 2, figsize=(8, 2.5 * nb))
    fig.suptitle("Comparison Original vs K-same-pixel", fontsize=14)

    for i in range(nb):
        orig_img, filename = original_images[i]
        indiv_img, _ = individual_anonymized[i]

        axes[i][0].imshow(orig_img, cmap='gray')
        axes[i][0].axis('off')
        axes[i][0].set_title(f"Original\n{filename}", fontsize=10)

        axes[i][1].imshow(indiv_img, cmap='gray')
        axes[i][1].axis('off')
        axes[i][1].set_title(f"K-Pixel\n{filename}", fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    output_path = os.path.join(output_folder, 'visualization.png')
    plt.savefig(output_path, format='png')
    print(f"📸 Visualization saved to {output_path}")
