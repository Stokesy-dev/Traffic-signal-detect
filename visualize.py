import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from data import preprocess_image # Assuming preprocess_image is needed for misclassified examples

def plot_first_conv_filters(model):
    """
    Plots the filters of the first convolutional layer.
    """
    # Get the weights of the first convolutional layer
    # Assuming the first Conv2D layer is named 'conv1'
    try:
        filters, biases = model.get_layer('conv1').get_weights()
    except ValueError:
        print("Error: 'conv1' layer not found in the model. Make sure the layer is named 'conv1'.")
        return

    # Normalize filter values to 0-1 for visualization
    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min)

    # Plot all 32 filters
    n_filters = filters.shape[3]
    # Determine grid size for plotting. A 4x8 or 6x6 grid could work for 32 filters.
    rows = 4
    cols = n_filters // rows
    if n_filters % rows != 0:
        cols += 1

    plt.figure(figsize=(cols * 2, rows * 2))
    for i in range(n_filters):
        ax = plt.subplot(rows, cols, i+1)
        # Display filter (assuming grayscale input, so filters are 3D: height, width, 1)
        plt.imshow(filters[:, :, 0, i], cmap='gray')
        plt.xticks([])
        plt.yticks([])
    plt.suptitle('First Convolutional Layer Filters')
    plt.show()

def plot_training_progress(history):
    """
    Plots training and validation loss and accuracy over epochs.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.show()

def display_misclassified_images(model, X_test_raw, X_test_preprocessed, y_test, class_names, num_display=10):
    """
    Displays examples of misclassified test set images with their original and preprocessed versions.
    """
    predictions = model.predict(X_test_preprocessed)
    predicted_classes = np.argmax(predictions, axis=1)

    misclassified_indices = np.where(predicted_classes != y_test)[0]
    np.random.shuffle(misclassified_indices)

    print(f"Found {len(misclassified_indices)} misclassified images.")
    print(f"Displaying {min(num_display, len(misclassified_indices))} examples...")

    plt.figure(figsize=(15, num_display * 2))
    for i, idx in enumerate(misclassified_indices[:num_display]):
        original_image = X_test_raw[idx]
        preprocessed_image = X_test_preprocessed[idx]
        true_label = y_test[idx]
        predicted_label = predicted_classes[idx]

        plt.subplot(num_display, 3, i*3 + 1)
        plt.imshow(original_image)
        plt.title(f"True: {class_names.get(true_label, true_label)}\nPred: {class_names.get(predicted_label, predicted_label)}", fontsize=8)
        plt.axis('off')
        
        plt.subplot(num_display, 3, i*3 + 2)
        plt.imshow(preprocessed_image.squeeze(), cmap='gray') # .squeeze() to remove channel dim
        plt.title("Preprocessed", fontsize=8)
        plt.axis('off')

        # Optional: Plot confidence of predicted class
        plt.subplot(num_display, 3, i*3 + 3)
        top_n_predictions = np.argsort(predictions[idx])[-3:][::-1] # Top 3 predictions
        top_n_confidences = predictions[idx][top_n_predictions]
        
        labels_text = [f"{class_names.get(p_id, p_id)} ({conf:.2f})" for p_id, conf in zip(top_n_predictions, top_n_confidences)]
        plt.barh(range(len(labels_text)), top_n_confidences, color='skyblue')
        plt.yticks(range(len(labels_text)), labels_text, fontsize=7)
        plt.xlabel("Confidence")
        plt.title("Top Predictions", fontsize=8)
        plt.gca().invert_yaxis()
        
    plt.tight_layout()
    plt.show()

def main():
    # Dummy model, history, and data for testing visualization functions
    # In a real scenario, these would come from the training pipeline in train.py
    print("Running visualization dummy functions...")
    dummy_model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (5, 5), activation='relu', input_shape=(32, 32, 1), name='conv1'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(43, activation='softmax')
    ])
    dummy_history = type('History', (object,), {
        'history': {
            'accuracy': [0.1, 0.2, 0.3, 0.4, 0.5],
            'val_accuracy': [0.05, 0.15, 0.25, 0.35, 0.45],
            'loss': [1.5, 1.2, 0.9, 0.6, 0.3],
            'val_loss': [1.6, 1.3, 1.0, 0.7, 0.4]
        }
    })()
    dummy_X_test_raw = np.random.randint(0, 256, (20, 32, 32, 3), dtype=np.uint8)
    dummy_X_test_preprocessed = np.random.rand(20, 32, 32, 1)
    dummy_y_test = np.random.randint(0, 43, 20)
    dummy_class_names = {i: f"Class {i}" for i in range(43)}

    # Plot first conv layer filters (dummy model only has one conv layer)
    plot_first_conv_filters(dummy_model)

    # Plot training progress
    plot_training_progress(dummy_history)

    # Display misclassified images (will be random with dummy data)
    display_misclassified_images(dummy_model, dummy_X_test_raw, dummy_X_test_preprocessed, dummy_y_test, dummy_class_names, num_display=5)

if __name__ == '__main__':
    main()
