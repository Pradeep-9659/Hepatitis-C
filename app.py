import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt
import pickle

# Use a non-interactive backend for matplotlib
import matplotlib
matplotlib.use('Agg')

app = Flask(__name__)

# Load the trained CNN model
model_cnn = load_model("hep_c_segmentation_cnn_model.h5")

# Load the trained prediction model
model_prediction = pickle.load(open("model.pkl", "rb"))

# Parameters
image_size = (128, 128)  # Image size used during training
UPLOAD_FOLDER = 'uploads'  # Folder to save uploaded images
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Store accuracy history for graphing
accuracy_history = []

# Function to preprocess the input image
def preprocess_image(image_path):
    image = load_img(image_path, target_size=image_size)  # Resize to model's input size
    image = img_to_array(image) / 255.0  # Normalize pixel values
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Function to predict and overlay the disease area on an input image
def predict_and_overlay_disease_area(image_path, true_mask=None):
    # Preprocess the image
    image = preprocess_image(image_path)
    
    # Predict segmentation mask
    prediction = model_cnn.predict(image)[0]
    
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

    # Save the blended image for display in the web app
    result_image_path = os.path.join('static', 'result_image.png')
    plt.imsave(result_image_path, blended_image)  # Save the blended image
    plt.close()  # Close the plot to free memory

    # Determine if disease is detected based on the binary mask
    disease_detected = np.sum(binary_mask_resized) > 0

    # Calculate accuracy if true_mask is provided
    accuracy = None
    if true_mask is not None:
        true_mask_resized = tf.image.resize(true_mask, (original_image.shape[0], original_image.shape[1])).numpy().squeeze()
        accuracy = np.sum(binary_mask_resized == true_mask_resized) / np.prod(binary_mask_resized.shape)
        
        # Append accuracy to history for plotting
        accuracy_history.append(accuracy)

    return result_image_path, disease_detected, accuracy

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        float_features = [float(x) for x in request.form.values()]
        features = [np.array(float_features)]
        prediction = model_prediction.predict(features)
        return render_template("predict.html", prediction_text="Patient HCV Stage is {}".format(prediction))
    return render_template("predict.html")  # Render the form on GET request

@app.route("/ct_scan", methods=["GET", "POST"])
def ct_scan():
    if request.method == "POST":
        file = request.files['file']
        if file:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
            file.save(file_path)

            # You can provide a true mask path here if available
            true_mask = None  # Set this to a loaded true mask if available for accuracy calculation

            result_image_path, disease_detected, accuracy = predict_and_overlay_disease_area(file_path, true_mask)

            return render_template("ct_scan.html", result_image=result_image_path, disease_detected=disease_detected, accuracy=accuracy if accuracy is not None else "N/A")
    return render_template("ct_scan.html")

@app.route("/")
def home():
    return render_template("index.html")

def plot_accuracy_history():
    plt.figure(figsize=(10, 5))
    plt.plot(accuracy_history, marker='o', linestyle='-', color='b')
    plt.title("Accuracy Over Time")
    plt.xlabel("Number of Predictions")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)  # Accuracy is between 0 and 1
    plt.grid()
    plt.savefig("static/accuracy_plot.png")  # Save the accuracy plot
    plt.close()

if __name__ == "__main__":
    app.run(debug=True)
