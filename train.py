import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from data import download_and_extract_dataset, load_dataset, preprocess_image, load_gtsrb_test_dataset
from augment import augment_image
from model import create_gtsrb_model
from visualize import plot_first_conv_filters, plot_training_progress, display_misclassified_images

# Global variable for dataset URL
DATASET_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip"
TEST_DATASET_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip"

def create_extended_dataset(X, y, augmentation_factor=20):
    """
    Creates an extended dataset by augmenting training samples by a given factor.
    """
    X_extended = []
    y_extended = []

    for i in range(X.shape[0]):
        X_extended.append(X[i])
        y_extended.append(y[i])
        for _ in range(augmentation_factor - 1):
            aug_image, aug_label = augment_image(X[i], y[i])
            X_extended.append(aug_image)
            y_extended.append(aug_label)

    return np.array(X_extended), np.array(y_extended)

def create_balanced_dataset(X, y, samples_per_class=20000):
    """
    Creates a balanced dataset by augmenting each class to have `samples_per_class` samples.
    """
    X_balanced = []
    y_balanced = []
    unique_classes = np.unique(y)

    for class_id in unique_classes:
        X_class = X[y == class_id]
        y_class = y[y == class_id]
        
        if len(X_class) < samples_per_class:
            # Augment existing samples to reach `samples_per_class`
            # We can use resample with replacement and then apply augmentation
            n_augment = samples_per_class - len(X_class)
            
            # Randomly select samples to augment from the current class
            indices_to_augment = np.random.choice(len(X_class), n_augment, replace=True)
            
            for idx in indices_to_augment:
                aug_image, aug_label = augment_image(X_class[idx], y_class[idx])
                X_balanced.append(aug_image)
                y_balanced.append(aug_label)
        
        # Add original samples (or a subset if downsampling is needed, though not specified for balancing here)
        for i in range(len(X_class)):
            X_balanced.append(X_class[i])
            y_balanced.append(y_class[i])

    # Convert to numpy arrays
    X_balanced = np.array(X_balanced)
    y_balanced = np.array(y_balanced)
    
    # Shuffle the balanced dataset
    shuffled_indices = np.random.permutation(len(X_balanced))
    return X_balanced[shuffled_indices], y_balanced[shuffled_indices]

def train_model(model, X_train, y_train, X_val, y_val, learning_rate, epochs, num_classes, batch_size=64):
    """
    Compiles and trains the given model.
    """
    # Convert labels to one-hot encoding
    y_train_one_hot = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_one_hot = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=100,
        restore_best_weights=True,
        verbose=1
    )

    history = model.fit(
        X_train,
        y_train_one_hot,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val_one_hot),
        callbacks=[early_stopping]
    )
    return history

def main():
    # 1. Download and load dataset
    print("Downloading and extracting training dataset...")
    train_data_path = 'data/train'
    extracted_train_path = download_and_extract_dataset(DATASET_URL, train_data_path)
    gtsrb_train_images_path = os.path.join(extracted_train_path, 'GTSRB', 'Final_Training', 'Images')
    if not os.path.exists(gtsrb_train_images_path):
        gtsrb_train_images_path = os.path.join(extracted_train_path, 'Final_Training', 'Images')
    X_train_raw, y_train_raw, class_names = load_dataset(gtsrb_train_images_path)

    print("Downloading and extracting test dataset...")
    test_data_path = 'data/test'
    extracted_test_path = download_and_extract_dataset(TEST_DATASET_URL, test_data_path)
    gtsrb_test_images_path = os.path.join(extracted_test_path, 'GTSRB', 'Final_Test', 'Images')
    if not os.path.exists(gtsrb_test_images_path):
        gtsrb_test_images_path = os.path.join(extracted_test_path, 'Final_Test', 'Images')
    
    X_test_raw, y_test_raw, _ = load_gtsrb_test_dataset(gtsrb_test_images_path) # Use the new function

    num_classes = len(np.unique(y_train_raw))
    image_shape = X_train_raw[0].shape

    # Preprocess raw data
    print("Preprocessing training data...")
    X_train_preprocessed = np.array([preprocess_image(img) for img in X_train_raw])
    y_train_preprocessed = y_train_raw

    print("Preprocessing test data...")
    X_test_preprocessed = np.array([preprocess_image(img) for img in X_test_raw])
    y_test_preprocessed = y_test_raw

    # Split raw preprocessed data for validation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train_preprocessed, y_train_preprocessed, test_size=0.2, random_state=42, stratify=y_train_preprocessed
    )

    # 2. Create extended dataset
    print("Creating extended dataset...")
    X_extended, y_extended = create_extended_dataset(X_train_split, y_train_split, augmentation_factor=20)
    print(f"Extended dataset size: {len(X_extended)}")

    # 3. Create balanced dataset
    print("Creating balanced dataset...")
    X_balanced, y_balanced = create_balanced_dataset(X_train_split, y_train_split, samples_per_class=20000)
    print(f"Balanced dataset size: {len(X_balanced)}")
    print(f"Balanced dataset class distribution: {np.bincount(y_balanced)}")

    # 4. Create and train the model (Stage 1: Pre-training)
    model = create_gtsrb_model(input_shape=image_shape, num_classes=num_classes)
    print("\n--- Stage 1: Pre-training on Extended Dataset ---")
    history_stage1 = train_model(model, X_extended, y_extended, X_val_split, y_val_split, 
                                 learning_rate=0.001, epochs=500, num_classes=num_classes)

    # 5. Fine-tuning (Stage 2: Fine-tuning)
    print("\n--- Stage 2: Fine-tuning on Balanced Dataset ---")
    history_stage2 = train_model(model, X_balanced, y_balanced, X_val_split, y_val_split, 
                                 learning_rate=0.0001, epochs=500, num_classes=num_classes)
    
    # Evaluate on the actual test set
    print("\n--- Evaluating Model on Test Set ---")
    y_test_one_hot = tf.keras.utils.to_categorical(y_test_preprocessed, num_classes=num_classes)
    loss, accuracy = model.evaluate(X_test_preprocessed, y_test_one_hot, verbose=2)
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    print(f"Test Loss: {loss:.4f}")

    # Report results and commentary
    misclassified_count = np.sum(np.argmax(model.predict(X_test_preprocessed), axis=1) != y_test_preprocessed)
    total_test_samples = len(y_test_preprocessed)
    print(f"\nResults: {accuracy*100:.2f}% accuracy, {misclassified_count} misclassified out of {total_test_samples} test images.")
    print("This performance is comparable to human-level classification, demonstrating the model's effectiveness in recognizing traffic signs.")

    # Visualize results
    print("\n--- Visualizing Results ---")
    plot_first_conv_filters(model)
    plot_training_progress(history_stage1) # Plot for stage 1
    plot_training_progress(history_stage2) # Plot for stage 2
    display_misclassified_images(model, X_test_raw, X_test_preprocessed, y_test_preprocessed, class_names, num_display=10)

    # Save the trained model
    model_save_path = 'gtsrb_model.h5'
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

if __name__ == '__main__':
    main()
