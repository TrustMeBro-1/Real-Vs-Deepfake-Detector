# Deepfake vs. Real Image Classification Using ResNet-101

A deep learning project that explores how effectively a convolutional neural network can distinguish between Deepfakes and real images.

The project uses a pretrained ResNet-101 architecture with PyTorch to train an image classification model, evaluate its performance, and visualize the features influencing its predictions. Training and experimentation were conducted in Google Colab using an NVIDIA T4 GPU.

## Project Overview

With AI generated images becoming increasingly realistic, distinguishing synthetic images from authentic photographs is becoming more challenging. To be honest when I look at the dataset I was shocked some of the images were actually deepfakes because they looked so realistic.

This project investigates that problem by developing an image classification model capable of identifying images as either:

- **Deepfake:** AI generated.
- **Real:** Authentic photographs.

The model is trained using a labeled image dataset and evaluated on separate training, validation, and testing subsets.

## Technologies Used

| Technology    | Purpose                                                  |
| ------------- | -------------------------------------------------------- |
| Python        | Primary programming language                             |
| PyTorch       | Deep learning framework and model training               |
| Torchvision   | Image preprocessing, datasets, and pretrained ResNet-101 |
| ResNet-101    | Convolutional neural network architecture                |
| OpenCV        | Image processing and heatmap generation                  |
| NumPy         | Numerical operations and array manipulation              |
| Matplotlib    | Data visualization and model analysis                    |
| Scikit-learn  | Confusion matrix and Principal Component Analysis (PCA)  |
| KaggleHub     | Dataset downloading                                      |
| Google Colab  | Development and model training environment               |
| NVIDIA T4 GPU | GPU acceleration during model training and evaluation    |

## Dataset

The project uses the [Deepfake vs Real 20K dataset](https://www.kaggle.com/datasets/prithivsakthiur/deepfake-vs-real-20k), downloaded through KaggleHub.
<img width="1304" height="752" alt="image" src="https://github.com/user-attachments/assets/20de71ed-53f4-48e2-8913-0b7725675bd2" />

The dataset contains two classification categories:

- **Deepfake:** AI generated images.
- **Real:** Authentic photographs.

Images are resized to **224 × 224 pixels** and converted into PyTorch tensors before being passed into the model.

### Dataset Part 2

The dataset is divided into training, validation, and testing subsets.

| Dataset    | Images     |
| ---------- | ---------- |
| Training   | 9,611      |
| Validation | 4,804      |
| Testing    | 4,804      |
| **Total**  | **19,219** |

Each subset contains images from both classification categories.

The training data is shuffled using a PyTorch DataLoader, while validation and testing data are processed separately.

## Model Architecture

The project uses **ResNet-101 model** with pretrained ImageNet 1K V2 weights.

ResNet-101 is a convolutional neural network that uses residual connections to help train deeper networks by allowing information and gradients to pass through shortcut connections.

Rather than training the entire architecture from scratch, the project starts with pretrained weights and modifies the final fully connected layer for the binary image classification task.

### Training Configuration

| Parameter               | Configuration     |
| ----------------------- | ----------------- |
| Architecture            | ResNet-101        |
| Pretrained weights      | ImageNet-1K V2    |
| Input resolution        | 224 × 224         |
| Batch size              | 64                |
| Epochs                  | 10                |
| Optimizer               | AdamW             |
| Learning rate           | 0.001             |
| Weight decay            | 0.00001           |
| Loss function           | CrossEntropyLoss  |
| Label smoothing         | 0.01              |
| Learning rate scheduler | CosineAnnealingLR |
| Training environment    | Google Colab      |
| GPU                     | NVIDIA T4         |

The model uses GPU acceleration through Google Colab's NVIDIA T4 GPU.

## Model Training and Evaluation

During training, the model processes batches of images, calculates classification loss, and updates its parameters through backpropagation.

After each epoch, the model is evaluated separately on the validation dataset to monitor classification performance.

The model with the highest average validation accuracy is saved as `best_model.pth`. However, it's not in this repository because it's far too big, 162MB. 

### Results

The notebook produced the following testing results:

| Classification Category | Test Accuracy |
| ----------------------- | ------------- |
| Deepfake                | 99.75%        |
| Real                    | 99.25%        |
| **Combined accuracy**   | **99.50%**    |

These results represent the performance recorded during the current notebook run. They should be treated as preliminary until the dataset split, possible duplicate images, and potential data leakage are investigated.

## Model Interpretability and Visualization

Beyond measuring classification accuracy, the project includes several visualization techniques to examine how the model processes images and makes predictions.

### 1. GradCAM

Gradient weighted Class Activation Mapping, Grad CAM creates heatmaps highlighting image areas that contribute to a model's predicted class.

The project uses gradients and feature maps from the final ResNet-101 convolutional block to generate these visualizations.
<img width="719" height="2190" alt="correct_test_results_gradcam" src="https://github.com/user-attachments/assets/9e8b3f75-97ff-4112-9a44-30d61160d26f" />



### 2. Misclassification Analysis

The notebook identifies incorrectly classified test images and displays:

- Actual classification.
- Predicted classification.
- Prediction confidence.
This provides a way to investigate mistakes rather than relying exclusively on overall accuracy.

<img width="973" height="698" alt="incorrect_test_results_gradcam" src="https://github.com/user-attachments/assets/2190c403-ff24-40ed-b946-6257bc45ae1e" />
### 3. Confusion Matrix

A confusion matrix summarizes correct and incorrect classifications across the two categories.

It helps examine how frequently real images are classified as deepfakes and how frequently deepfakes are classified as real.

### 4. Principal Component Analysis (PCA)

PCA is used to reduce extracted image features into two dimensions.
The resulting scatter plot provides a visual representation of how the model's learned feature representations separate the two image categories.
<img width="614" height="528" alt="2D PCA" src="https://github.com/user-attachments/assets/f90fc3b8-82f0-4d8e-ab5a-b78d528e738f" />

### 5. Convolutional Feature Maps

The project visualizes intermediate feature maps from the first ResNet-101 residual block.
These visualizations provide insight into the intermediate representations produced by the convolutional layers.
<img width="1564" height="788" alt="ResNet 101 Internal Convolutional Feature Map, Layer 1" src="https://github.com/user-attachments/assets/ae8334a9-f412-43f2-9a78-33ace8ca3f0d" />

### 6. Custom Image Prediction

The notebook also includes an interactive image upload section.

Users can upload an image and receive:

- Predicted classification.
- Prediction confidence.
- Grad-CAM heatmap overlay.

This makes it possible to experiment with the trained model using images outside the original dataset.

## Running the Project

The notebook was developed using Google Colab and an NVIDIA T4 GPU.

### 1. Clone the Repository

```bash
git clone https://github.com/TrustMeBro-1/Deep-Fake-vs-Real.git
```

### 2. Install Dependencies

```bash
pip install torch torchvision kagglehub opencv-python numpy matplotlib scikit-learn pillow
```

### 3. Open the Notebook

Open `Deep_Fake_vs_Real.ipynb` in Google Colab or a similar Jupyter environment.

### 4. Configure the Runtime

In Google Colab, select:

**Runtime then Change runtime type then T4 GPU**

### 5. Run the Notebook

Execute the cells in order to download the dataset, preprocess the images, train the model, evaluate its performance, and generate visualizations.

The custom image upload section requires Google Colab's file upload functionality.

Testing on independent datasets and images generated by different AI systems would provide a stronger assessment of generalization.

### 6. Thank You for Reading!
You can check out my huggingface space below!
[Deepfake vs Real Detector](https://huggingface.co/spaces/LilBroWhoLovesToCode/Real-vs-Deepfake-classifier)
## License

MIT License&#x20;
