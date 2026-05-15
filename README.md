# Face & Gender Classification (ResNet50) 🧑👩

This project is a deep learning computer vision model built with PyTorch. It leverages transfer learning using the powerful **ResNet50** architecture to classify facial images into two categories: **Male** and **Female**.

## ✨ Features
- **Transfer Learning**: Utilizes pre-trained `ResNet50` weights for highly accurate and fast convergence.
- **Robust Training Pipeline**: Includes dynamic image transformations, resizing, and normalization suited for PyTorch models.
- **Data Splitting**: Automatically splits the training dataset into training (80%) and validation (20%) sets.
- **Checkpointing**: Implements a robust checkpoint system (`checkpoint.pth`). If the training process is interrupted, it can resume automatically from the last saved epoch!
- **Evaluation**: Calculates both validation accuracy during training and test accuracy on unseen data after training.

## 🛠️ Prerequisites & Installation
To run this project, you need Python installed on your system along with the PyTorch ecosystem.

1. Install the required Python packages using pip:
```bash
pip install torch torchvision
```
*(Note: If you have a dedicated NVIDIA GPU, make sure to install the CUDA version of PyTorch from the official website for much faster training).*

## 📂 Project Structure
- `train.py`: The main script containing the data loaders, model definition, training loop, and evaluation logic.
- `model.pth`: The final saved weights of the trained model (Ignored in Git due to large file size).
- `checkpoint.pth`: The state dictionary of the model and optimizer at the last epoch (Ignored in Git).

## 🚀 How to Run the Project
1. **Prepare Your Dataset**: Ensure your dataset is structured correctly using PyTorch's `ImageFolder` format. You will need to update the dataset paths in `train.py` (lines 17-18) to point to your local directories:
   - `train/` -> contains subfolders for each class (e.g., `Male/`, `Female/`)
   - `test/` -> contains subfolders for each class
2. **Run the Training**:
   Open your terminal and execute:
   ```bash
   python train.py
   ```
3. **Monitor Progress**: The script will output the loss and validation accuracy for each epoch. If stopped, running it again will automatically resume from the last saved checkpoint.
4. **Final Model**: Once 25 epochs are completed, the final weights are saved to `model.pth` and the test accuracy is printed.

---
*Developed as an advanced deep learning application for computer vision and face attribute recognition.*
