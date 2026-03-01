###### THL311 - HW2 ##############

import numpy as np

# Data for class ω1
data_w1 = np.array([
    [0.42, -0.087, 0.58],
    [-0.2, -3.3, -4.8],
    [1.3, -0.32, 1.7],
    [0.39, 0.71, 2.3],
    [-1.6, -5.3, -1.5],
    [-0.029, 0.89, -4.7],
    [-0.23, 1.9, -0.45],
    [0.27, -0.3, 0.87],
    [-1.9, 0.76, -2.1],
    [0.87, -1, -2.6]
])

# Data for class ω2
data_w2 = np.array([
    [-0.4, 0.58, 0.089],
    [-0.31, 0.27, -0.04],
    [0.38, 0.055, -0.035],
    [-0.15, 0.53, 0.011],
    [-0.35, 0.47, 0.034],
    [0.17, 0.69, 0.1],
    [-0.011, 0.55, -0.18],
    [-0.27, 0.61, 0.12],
    [-0.065, 0.49, 0.0012],
    [-0.12, 0.054, -0.063]
])

#Question_a
# Calculate the mean (μ) for each feature of class ω1
mu_w1 = np.mean(data_w1,axis = 0)

# Calculate the variance (σ²) for each feature of class ω1
sigma_w1 = np.var(data_w1, axis = 0,ddof = 1)

# Print the results for class ω1
print("MLE for mean (μ) for each feature of class ω1:\n", mu_w1)
print("MLE for variance (σ²) for each feature of class ω1:\n", sigma_w1)


#Quesion_b
#Pair1(x1,x2)
data_w1_pair1 = data_w1[:,[0,1]]
mu_w1_pair1 = np.mean(data_w1_pair1,axis = 0)
sigma_w1_pair1 = np.cov(data_w1_pair1,rowvar=False)

print("Pair 1 (x1, x2):")
print("Mean (μ):\n", mu_w1_pair1)
print("Covariance matrix (Σ):\n", sigma_w1_pair1)

#Pair2(x1,x3)
data_w1_pair2 = data_w1[:,[0,2]]
mu_w1_pair2 = np.mean(data_w1_pair2,axis = 0)
sigma_w1_pair2 = np.cov(data_w1_pair2,rowvar=False)

print("Pair 2 (x1, x3):")
print("Mean (μ):\n", mu_w1_pair2)
print("Covariance matrix (Σ):\n", sigma_w1_pair2)

#Pair3(x2,x3)
data_w1_pair3 = data_w1[:,[1,2]]
mu_w1_pair3 = np.mean(data_w1_pair3,axis = 0)
sigma_w1_pair3 = np.cov(data_w1_pair3,rowvar=False)

print("Pair 3 (x2, x3):")
print("Mean (μ):\n", mu_w1_pair3)
print("Covariance matrix (Σ):\n", sigma_w1_pair3)

#Question3
#Calculate the mean and covariance matrix for the 3D Gaussian distribution of class ω1
mu_w1_3x3 = np.mean(data_w1, axis = 0)
sigma_w1_3x3 = np.cov(data_w1,rowvar=False)

print("Mean (μ):\n", mu_w1_3x3)
print("Covariance matrix (Σ):\n", sigma_w1_3x3)

#Question4
#Calculate the mean and diagonal covariance matrix for class ω2
mu_w2_3x3 = np.mean(data_w2, axis = 0)
sigma_w2 = np.var(data_w2, ddof = False , axis = 0)
sigma_matrix = np.diag(sigma_w2)

print("MLE for mean (μ) for class ω2:\n", mu_w2_3x3)
print("MLE for Covariance matrix (Σ) for class ω2:\n",sigma_matrix)


