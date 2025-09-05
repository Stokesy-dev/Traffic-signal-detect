# German Traffic Sign Classification

This project implements a convolutional neural network for classifying German traffic signs, inspired by the article "Traffic signs classification with a convolutional network" by Alex Staravoitau.

## Project Structure

- `README.md`: Project overview and setup instructions.
- `.gitignore`: Specifies intentionally untracked files to ignore.
- `requirements.txt`: Lists Python dependencies.
- `data.py`: Handles dataset download, loading (training and testing), and preprocessing (grayscale conversion, normalization, localized histogram equalization).
- `augment.py`: Implements data augmentation techniques including flipping, rotation, and projection warp.
- `model.py`: Defines the Multi-Scale Convolutional Neural Network architecture.
- `train.py`: Orchestrates the training pipeline, including dataset preparation, two-stage training, model evaluation, and visualization calls.
- `visualize.py`: Contains functions for plotting convolutional filters, training progress, and misclassified images.

## Setup and Installation

1.  **Clone the repository:**

    ```bash
    git clone <repository_url>
    cd traffic-signal-detect
    ```

2.  **Create a virtual environment (recommended):**

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## Usage

To run the entire training and evaluation pipeline, execute the `train.py` script:

```bash
python train.py
```

This script will:
- Download and extract the German Traffic Sign Dataset (both training and test sets).
- Preprocess the images.
- Create extended and balanced datasets through augmentation.
- Train the CNN model in two stages (pre-training and fine-tuning).
- Evaluate the model on the test set.
- Generate and display visualizations (first convolutional layer filters, training/validation plots, misclassified images).
- Save the trained model as `gtsrb_model.h5`.

## Expected Output

The script will print progress messages to the console, including dataset statistics, training logs for each stage, and the final test accuracy. Several plots will be displayed, showing model filters, training history, and examples of misclassified images.
