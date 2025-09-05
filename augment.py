import numpy as np
import tensorflow as tf
from skimage.transform import rotate, warp, ProjectiveTransform
from skimage.exposure import equalize_adapthist
from PIL import Image

# Define flipping rules based on the German Traffic Sign Dataset
# This mapping is derived from common knowledge about traffic signs and the article's description.
# You might need to refine this based on actual dataset analysis if specific IDs are ambiguous.
FLIP_MAP = {
    # Self-flippable signs (horizontal flip) - class remains the same
    11: 11,  # Right-of-way at the next intersection
    12: 12,  # Priority road
    13: 13,  # Yield
    15: 15,  # No vehicles
    17: 17,  # No entry
    26: 26,  # Traffic signals
    30: 30,  # Beware of ice/snow
    32: 32,  # End of all speed and pass limits
    33: 33,  # Turn right ahead
    34: 34,  # Turn left ahead
    35: 35,  # Ahead only
    36: 36,  # Go straight or right
    37: 37,  # Go straight or left
    38: 38,  # Keep right
    39: 39,  # Keep left
    40: 40,  # Roundabout mandatory
    # Cross-flippable signs (horizontal flip) - class changes
    18: 19,  # General caution -> Dangerous curve to the left
    19: 18,  # Dangerous curve to the left -> General caution
    20: 21,  # Dangerous curve to the right -> Double curve (first left)
    21: 20,  # Double curve (first left) -> Dangerous curve to the right
    # Add other cross-flippable signs as needed. This is a simplified example.
    # The article implies a more comprehensive mapping would be required.
}

def horizontal_flip(image, label):
    """
    Applies horizontal flip to the image and updates the label if it's a cross-flippable sign.
    """
    if label in FLIP_MAP:
        flipped_image = np.fliplr(image)
        new_label = FLIP_MAP[label]
        return flipped_image, new_label
    else:
        return image, label

def random_rotation(image, max_angle=15):
    """
    Applies a random rotation to the image.
    """
    angle = np.random.uniform(-max_angle, max_angle)
    # Ensure image is 3D for skimage.transform.rotate if it's grayscale (H, W, 1)
    if image.ndim == 2:
        image = np.expand_dims(image, axis=-1)
    rotated_image = rotate(image, angle, mode='edge')
    return rotated_image

def random_projection_warp(image, strength=0.2):
    """
    Applies a random projective transformation to the image.
    """
    rows, cols = image.shape[:2]
    
    # Define source points (corners of the image)
    src_cols = np.array([0, cols, cols, 0])
    src_rows = np.array([0, 0, rows, rows])
    src = np.array([src_cols, src_rows]).T

    # Define destination points with random perturbation
    # Adding some random offset to each corner
    dst_cols = src_cols + np.random.uniform(-strength, strength, 4) * cols
    dst_rows = src_rows + np.random.uniform(-strength, strength, 4) * rows
    dst = np.array([dst_cols, dst_rows]).T

    tform = ProjectiveTransform()
    tform.estimate(src, dst)
    
    warped_image = warp(image, tform, output_shape=(rows, cols), mode='edge')
    return warped_image

def augment_image(image, label):
    """
    Applies a sequence of data augmentation techniques to a single image.
    """
    augmented_image, augmented_label = horizontal_flip(image, label)
    augmented_image = random_rotation(augmented_image)
    augmented_image = random_projection_warp(augmented_image)
    
    return augmented_image, augmented_label

def main():
    # Example usage (assuming a dummy image and label)
    # In a real scenario, this would be integrated with the data loading pipeline.
    dummy_image = np.random.rand(32, 32, 1) # Example grayscale image
    dummy_label = 18 # Example label that is cross-flippable

    print(f"Original image shape: {dummy_image.shape}, label: {dummy_label}")
    
    augmented_image, augmented_label = augment_image(dummy_image, dummy_label)
    
    print(f"Augmented image shape: {augmented_image.shape}, new label: {augmented_label}")
    assert augmented_image.shape == dummy_image.shape
    
    # Test a self-flippable sign
    dummy_label_self = 11
    augmented_image_self, augmented_label_self = augment_image(dummy_image, dummy_label_self)
    print(f"Augmented self-flippable label: {augmented_label_self}")
    assert augmented_label_self == dummy_label_self

if __name__ == "__main__":
    main()
