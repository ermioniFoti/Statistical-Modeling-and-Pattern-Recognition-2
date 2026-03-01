# Statistical Modeling & Pattern Recognition - Assignment 2

A collection of machine learning algorithms focusing on classification, clustering, and neural networks. This project was developed as the **2nd Assignment** for the **Statistical Modeling and Pattern Recognition (THL311)** course at the **Technical University of Crete** (Spring 2024).

## 📌 Project Overview
This assignment covers a broad spectrum of statistical learning techniques, including linear classifiers (Perceptron), probabilistic models (Logistic Regression, Maximum Likelihood), unsupervised learning (K-Means), and Deep Learning (Neural Networks & CNNs). The project involves both theoretical derivation and practical implementation in **Python**.

## 🚀 Key Topics & Implementations

### 1. Perceptron Algorithm
Implementation of the classic Perceptron algorithm (batch mode) for multi-class classification.
* **Dataset:** 20 samples distributed across 4 classes ($\omega_1, \omega_2, \omega_3, \omega_4$).
* **Task:**
    * Visualize samples with distinct colors.
    * Train the Perceptron starting with zero weights ($a=0$).
    * Classify pairs of classes: ($\omega_1$ vs $\omega_2$), ($\omega_2$ vs $\omega_3$), and ($\omega_3$ vs $\omega_4$).
    * Plot decision boundaries and analyze convergence speed (number of epochs).


### 2. Logistic Regression (Analytical Gradient)
Implementation of Logistic Regression from scratch to predict university admission based on exam scores.
* **Theory:**
    * Derivation of the gradient $\frac{\partial J(\theta)}{\partial \theta_j}$ for the Cross-Entropy loss function.
* **Implementation (`MyLogit.py`):**
    * **Sigmoid Function:** $f(z) = \frac{1}{1+e^{-z}}$.
    * **Cost & Gradient:** Implementation of $J(\theta)$ and $\nabla J(\theta)$.
    * **Optimization:** Using `scipy.optimize` to find optimal parameters.
    * **Prediction:** Estimating admission probability for a student with scores 45 and 85.


### 3. Maximum Likelihood Estimation (MLE)
Estimation of Gaussian distribution parameters ($\mu, \Sigma$) using MLE on 3D data.
* **Tasks:**
    * **1D Estimation:** Calculate $\hat{\mu}, \hat{\sigma}^2$ for each feature independently.
    * **2D Estimation:** Calculate parameters for all pairs of features assuming a 2D Gaussian.
    * **3D Estimation:** Calculate full parameters for the 3D Gaussian distribution.
    * **Diagonal Covariance:** Estimate parameters assuming features are independent (diagonal $\Sigma$).
* **Analysis:** Comparison of estimated parameters across different assumptions.

### 4. Clustering (K-Means) & Image Compression
Implementation of K-Means clustering to compress images by reducing their color palette.
* **Implementation (`myImageCompression.py`):**
    * `findClosestCentroids`: Assigns each pixel to the nearest cluster center.
    * `computeCentroids`: Updates cluster centers based on mean pixel values.
* **Application:** Compressing `Fruit.png` by clustering pixel colors into $K$ distinct colors and analyzing the compression ratio.


### 5. Neural Networks
This section offers two alternative paths (5a or 5b).

#### 5a. Simple Neural Network (NumPy)
Implementation of a fully connected neural network from scratch without Deep Learning frameworks.
* **Theory:** Derivation of Backpropagation equations for Cross-Entropy loss and Sigmoid activation.
* **Implementation:**
    * Training a dense network on the **MNIST** dataset (handwritten digits).
    * Experimentation with Learning Rate, Batch Size, and Architectures.

#### 5b. Convolutional Neural Networks (TensorFlow/Keras)
Development of CNNs for image classification using the **Fashion-MNIST** dataset.
* **Baseline:** Training a Dense Neural Network and analyzing Overfitting.
* **Optimization:** Comparing optimizers (Adam, SGD, RMSprop, etc.).
* **CNN Architecture:**
    * Implementing a deep CNN with **Conv2D**, **MaxPooling**, and **Dense** layers.
    * **Regularization:** Adding Batch Normalization and Dropout to improve generalization.
    * **Preprocessing:** Reshaping data to `(N, 28, 28, 1)`.


## ⚠️ Data Availability
**Note:** For reasons of storage, the datasets (MNIST, Fashion-MNIST, etc.) are not included in this repository. You must download the necessary data files separately and place them in the appropriate directory to run the scripts.

## 🛠️ Tech Stack
* **Language:** Python
* **Libraries:** NumPy, Matplotlib, SciPy, TensorFlow/Keras.
* **Key Scripts:**
    * `MyLogit.py`: Logistic Regression implementation.
    * `myImageCompression.py`: K-Means implementation.
    * `fashion.py`: Fashion-MNIST Neural Network script.


---
*Developed for the School of Electrical and Computer Engineering, Technical University of Crete.*
