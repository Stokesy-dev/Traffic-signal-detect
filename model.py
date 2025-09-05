import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

def create_gtsrb_model(input_shape, num_classes):
    """
    Creates the Multi-Scale Convolutional Neural Network model for GTSRB classification.
    Architecture based on the navoshta.com article.
    """
    input_tensor = tf.keras.Input(shape=input_shape)

    # Layer 1: Conv -> MaxPool -> Dropout
    conv1 = layers.Conv2D(32, (5, 5), activation='relu', padding='valid', name='conv1')(input_tensor)
    pool1 = layers.MaxPool2D((2, 2), strides=(1, 1), name='pool1')(conv1)
    dropout1 = layers.Dropout(0.1, name='dropout1')(pool1) # Keep probability 0.9

    # Layer 2: Conv -> MaxPool -> Dropout
    conv2 = layers.Conv2D(64, (5, 5), activation='relu', padding='valid', name='conv2')(dropout1)
    pool2 = layers.MaxPool2D((2, 2), strides=(1, 1), name='pool2')(conv2)
    dropout2 = layers.Dropout(0.2, name='dropout2')(pool2) # Keep probability 0.8

    # Layer 3: Conv -> MaxPool -> Dropout
    conv3 = layers.Conv2D(128, (5, 5), activation='relu', padding='valid', name='conv3')(dropout2)
    pool3 = layers.MaxPool2D((2, 2), strides=(1, 1), name='pool3')(conv3)
    dropout3 = layers.Dropout(0.3, name='dropout3')(pool3) # Keep probability 0.7

    # Multi-scale pooling branches (as described in the article, "branched pooling upstream")
    # This implies taking outputs from different layers and concatenating them.
    # For simplicity and common practice, we'll flatten and concatenate the outputs of max-pooled layers.
    flatten1 = layers.Flatten()(pool1)
    flatten2 = layers.Flatten()(pool2)
    flatten3 = layers.Flatten()(pool3)

    # Concatenate features from different scales
    # Note: The article isn't super explicit about *how* multi-scale is done,
    # but concatenating flattened pooled outputs is a common interpretation.
    concatenated_features = layers.concatenate([flatten1, flatten2, flatten3], axis=-1)

    # Fully Connected Layer with L2 regularization and Dropout
    fc1 = layers.Dense(
        1024,
        activation='relu',
        kernel_regularizer=regularizers.l2(0.0001), # L2 regularization lambda=0.0001
        name='fc1'
    )(concatenated_features)
    dropout_fc1 = layers.Dropout(0.5, name='dropout_fc1')(fc1) # Keep probability 0.5

    # Output layer
    output_tensor = layers.Dense(num_classes, activation='softmax', name='output')(dropout_fc1)

    model = models.Model(inputs=input_tensor, outputs=output_tensor)
    return model

def main():
    # Example usage
    input_shape = (32, 32, 1) # Example for grayscale 32x32 image
    num_classes = 43 # German Traffic Sign Dataset has 43 classes

    model = create_gtsrb_model(input_shape, num_classes)
    model.summary()

if __name__ == '__main__':
    main()
