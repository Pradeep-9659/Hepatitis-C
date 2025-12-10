import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt

# Load the trained model
model = load_model("hep_c_segmentation_cnn_model.h5")
# Parameters
image_size = (128, 128)  # Image size used during training

# Function to preprocess the input image
def preprocess_image(image_path):
    image = load_img(image_path, target_size=image_size)  # Resize to model's input size
    image = img_to_array(image) / 255.0  # Normalize pixel values
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Function to predict and overlay the disease area on an input image
def predict_and_overlay_disease_area(image_path):
    # Preprocess the image
    image = preprocess_image(image_path)
    
    # Predict segmentation mask
    prediction = model.predict(image)[0]
    
    # Threshold the prediction to create a binary mask
    threshold = 0.5
    binary_mask = (prediction > threshold).astype(np.uint8)
    
    # Load the original image for overlay
    original_image = load_img(image_path)
    original_image = img_to_array(original_image) / 255.0  # Normalize pixel values
    
    # Resize the mask to match the original image size for overlay
    binary_mask_resized = tf.image.resize(binary_mask, (original_image.shape[0], original_image.shape[1]))
    binary_mask_resized = binary_mask_resized.numpy().squeeze()
    
    # Create a red overlay for the affected area
    overlay = np.zeros_like(original_image)
    overlay[..., 0] = binary_mask_resized  # Red channel
    
    # Blend the overlay with the original image
    blended_image = np.clip(original_image + overlay * 0.5, 0, 1)  # Adjust transparency as needed
    
    # Plot the original image, mask, and overlay
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    ax1.imshow(original_image)
    ax1.set_title("Original Image")
    ax1.axis("off")
    
    ax2.imshow(binary_mask_resized, cmap="gray")
    ax2.set_title("Predicted Disease Mask")
    ax2.axis("off")
    
    ax3.imshow(blended_image)
    ax3.set_title("Affected Area Highlighted")
    ax3.axis("off")
    
    plt.show()
    
    # Determine if disease is detected based on the binary mask
    if np.sum(binary_mask_resized) > 0:
        print("Disease detected in the image.")
    else:
        print("No disease detected in the image.")

# Test with an example image path
image_path = r"000.png"  # Replace with the actual path to the test image
predict_and_overlay_disease_area(image_path)
