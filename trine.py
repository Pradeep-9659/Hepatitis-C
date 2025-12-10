import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input, UpSampling2D, Reshape
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import gc

# Clear previous sessions and enable garbage collection
tf.keras.backend.clear_session()
gc.collect()

# Paths to training and test data
train_images_path = r"C:\Users\pprad\OneDrive\Desktop\Hepatitis_C_Virus_Early_Prediction-main\div-images\train"
test_images_path = r"C:\Users\pprad\OneDrive\Desktop\Hepatitis_C_Virus_Early_Prediction-main\div-images\test"
image_size = (128, 128)  # Resizing to 128x128 for CNN model

# Check if paths exist
if not os.path.exists(train_images_path):
    raise FileNotFoundError(f"Train path does not exist: {train_images_path}")
if not os.path.exists(test_images_path):
    raise FileNotFoundError(f"Test path does not exist: {test_images_path}")

# Load images and masks
def load_images_from_folder(folder_path):
    images = []
    masks = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".png") and "_mask" not in filename:
            # Load the image
            image = load_img(os.path.join(folder_path, filename), target_size=image_size)
            image = img_to_array(image) / 255.0
            images.append(image)

            # Load the corresponding mask
            mask_path = os.path.join(folder_path, filename.replace(".png", "_mask.png"))
            if os.path.exists(mask_path):
                mask = load_img(mask_path, target_size=image_size, color_mode="grayscale")
                mask = img_to_array(mask) / 255.0
                masks.append(mask)
            else:
                print(f"Mask not found for {filename}, skipping.")

    return np.array(images), np.array(masks)

# Load training and test data
train_images, train_masks = load_images_from_folder(train_images_path)
test_images, test_masks = load_images_from_folder(test_images_path)

# Define a CNN model for segmentation
def cnn_segmentation_model(input_size=(128, 128, 3)):
    model = Sequential()

    # Encoding layers
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same', input_shape=input_size))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Decoding layers (upsampling)
    model.add(UpSampling2D(size=(2, 2)))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'))

    model.add(UpSampling2D(size=(2, 2)))
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same'))

    model.add(UpSampling2D(size=(2, 2)))
    model.add(Conv2D(1, kernel_size=(3, 3), activation='sigmoid', padding='same'))

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Create and compile the model
model = cnn_segmentation_model()

# Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(train_images, train_masks, test_size=0.2, random_state=42)

# Train the model with reduced batch size
history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=12,
    batch_size=4  # Reduced batch size for memory efficiency
)

# Save the model
model.save("hep_c_segmentation_cnn_model.h5")

# Evaluate the model on test data
test_loss, test_accuracy = model.evaluate(test_images, test_masks)
print(f"Test Loss: {test_loss}")
print(f"Test Accuracy: {test_accuracy}")

# Optional: Visualize predictions
def plot_sample(image, mask, prediction):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
    ax1.set_title("Original Image")
    ax1.imshow(image)
    ax2.set_title("True Mask")
    ax2.imshow(mask.squeeze(), cmap="gray")
    ax3.set_title("Predicted Mask")
    ax3.imshow(prediction.squeeze(), cmap="gray")
    plt.show()

# Show a sample of predictions
for i in range(5):
    image = test_images[i]
    mask = test_masks[i]
    prediction = model.predict(np.expand_dims(image, axis=0))[0]
    plot_sample(image, mask, prediction)
