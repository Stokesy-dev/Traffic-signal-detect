import os
import zipfile
import requests
import numpy as np
import pandas as pd
from skimage import exposure
from PIL import Image

def download_and_extract_dataset(url, path='data'):
    """
    Downloads and extracts the German Traffic Sign Dataset.
    """
    if not os.path.exists(path):
        os.makedirs(path)

    zip_file_name = os.path.join(path, 'traffic-signs-data.zip')

    if not os.path.exists(zip_file_name):
        print(f"Downloading dataset from {url}...")
        response = requests.get(url, stream=True)
        with open(zip_file_name, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")
    else:
        print("Dataset zip file already exists.")

    extract_path = os.path.join(path, 'GTSDB')
    if not os.path.exists(extract_path):
        print(f"Extracting dataset to {extract_path}...")
        with zipfile.ZipFile(zip_file_name, 'r') as zip_ref:
            zip_ref.extractall(path)
        print("Extraction complete.")
    else:
        print("Dataset already extracted.")
    return extract_path

def load_dataset(data_dir):
    """
    Loads the German Traffic Sign Dataset from the specified directory.
    Assumes a structure where images are in subdirectories named after class IDs.
    Also loads `signnames.csv` for class labels.
    """
    X = []
    y = []
    class_dirs = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])

    for class_id_str in class_dirs:
        class_id = int(class_id_str)
        class_path = os.path.join(data_dir, class_id_str)
        for img_name in os.listdir(class_path):
            if img_name.endswith('.ppm'):
                img_path = os.path.join(class_path, img_name)
                img = Image.open(img_path)
                X.append(np.array(img))
                y.append(class_id)
    
    X = np.array(X)
    y = np.array(y)

    # Load class names
    signnames_path = os.path.join(data_dir, 'signnames.csv')
    if os.path.exists(signnames_path):
        signnames = pd.read_csv(signnames_path)
        class_names = dict(zip(signnames['ClassId'], signnames['SignName']))
    else:
        class_names = None
        print(f"Warning: signnames.csv not found at {signnames_path}")

    return X, y, class_names

def load_gtsrb_test_dataset(data_dir):
    """
    Loads the German Traffic Sign Test Dataset from the specified directory
    using the GT-final_test.csv for labels.
    """
    X_test = []
    y_test = []
    
    # Path to the test CSV file
    csv_path = os.path.join(data_dir, 'GT-final_test.csv')
    
    if not os.path.exists(csv_path):
        print(f"Error: GT-final_test.csv not found at {csv_path}")
        return np.array([]), np.array([]), None

    test_labels_df = pd.read_csv(csv_path, sep=';')

    for index, row in test_labels_df.iterrows():
        img_path = os.path.join(data_dir, row['Filename'])
        if os.path.exists(img_path):
            img = Image.open(img_path)
            X_test.append(np.array(img))
            y_test.append(row['ClassId'])
        else:
            print(f"Warning: Image {img_path} not found.")

    X_test = np.array(X_test)
    y_test = np.array(y_test)

    # Load class names (assuming signnames.csv is in the training data path or project root)
    # For now, let's assume it's available where training data was extracted or main `data` folder
    signnames_path = os.path.join(os.path.dirname(data_dir), 'signnames.csv')
    if not os.path.exists(signnames_path):
        signnames_path = os.path.join(os.path.dirname(os.path.dirname(data_dir)), 'train', 'GTSRB', 'signnames.csv') # common case
        if not os.path.exists(signnames_path):
            signnames_path = os.path.join(os.path.dirname(os.path.dirname(data_dir)), 'train', 'Final_Training', 'Images', 'signnames.csv') # another common case
            if not os.path.exists(signnames_path):
                print(f"Warning: signnames.csv not found for test set at {signnames_path} or default locations.")
                class_names = None
            else:
                signnames = pd.read_csv(signnames_path)
                class_names = dict(zip(signnames['ClassId'], signnames['SignName']))
        else:
            signnames = pd.read_csv(signnames_path)
            class_names = dict(zip(signnames['ClassId'], signnames['SignName']))
    else:
        signnames = pd.read_csv(signnames_path)
        class_names = dict(zip(signnames['ClassId'], signnames['SignName']))


    return X_test, y_test, class_names

def preprocess_image(image):
    """
    Applies preprocessing steps to a single image:
    1. Grayscale conversion (Y channel from YCbCr)
    2. Normalization to [0, 1]
    3. Localized Histogram Equalization (equalize_adapthist)
    """
    # 1. Grayscale conversion (Y channel)
    # Convert to PIL Image for YCbCr conversion, then back to numpy for processing
    img_pil = Image.fromarray(image)
    img_ycbcr = img_pil.convert('YCbCr')
    img_y = np.array(img_ycbcr)[:, :, 0] # Extract Y channel

    # 2. Normalization to [0, 1]
    img_normalized = img_y / 255.0

    # 3. Localized Histogram Equalization
    # clip_limit and tile_grid_size are common parameters for equalize_adapthist
    img_equalized = exposure.equalize_adapthist(img_normalized, clip_limit=0.03, tile_grid_size=(8, 8))

    # Expand dimension to (height, width, 1) to be consistent with CNN input
    return np.expand_dims(img_equalized, axis=-1)

def main():
    dataset_url = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip" # This is for training images, test images needs to be handled
    data_path = 'data'
    extracted_path = download_and_extract_dataset(dataset_url, data_path)

    # The GTSRB dataset structure has training images in a 'GTSRB/Final_Training/Images' subdirectory
    # and then class-wise subdirectories.
    # We need to adjust the path to load the actual images.
    gtsrb_train_path = os.path.join(extracted_path, 'GTSRB', 'Final_Training', 'Images')
    if not os.path.exists(gtsrb_train_path):
        print(f"Adjusting path to: {os.path.join(extracted_path, 'Final_Training', 'Images')}")
        gtsrb_train_path = os.path.join(extracted_path, 'Final_Training', 'Images') # Sometimes it extracts directly
    
    X_train, y_train, class_names = load_dataset(gtsrb_train_path)

    print(f"Original training data shape: {X_train.shape}, labels shape: {y_train.shape}")
    print(f"Number of classes: {len(np.unique(y_train))}")
    if class_names:
        print(f"First 5 class names: {list(class_names.items())[:5]}")

    # Apply preprocessing to a sample image
    if len(X_train) > 0:
        sample_image = X_train[0]
        preprocessed_sample = preprocess_image(sample_image)
        print(f"Original image shape: {sample_image.shape}")
        print(f"Preprocessed image shape: {preprocessed_sample.shape}")

if __name__ == '__main__':
    main()
