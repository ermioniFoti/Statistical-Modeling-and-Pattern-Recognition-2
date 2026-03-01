
import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from skimage.transform import resize

# Randomly select initial centroids from the dataset.
def initialize_centroids(X, K):
    ### YOUR CODE HERE
    random_indices = np.random.choice(X.shape[0], K, replace=False)
    centroids = X[random_indices]
    return centroids

# Finds the closest centroid for each sample2673
def find_closest_centroids(X, centroids):
    ### YOUR CODE HERE
    #Question_a
    m = X.shape[0]  # Number of samples
    
    distances = np.zeros((m, centroids.shape[0]))
    for i in range(m):
        distances[i, :] = np.linalg.norm((X[i] - centroids) ** 2, axis=1)
    
    # Find the index of the closest centroid for each sample
    idx = np.argmin(distances, axis=1)
    return idx

# Compute the mean of samples assigned to each centroid
def compute_centroids(X, idx, K):
    ### YOUR CODE HERE
    centroids =  np.array([X[idx == k].mean(axis=0) for k in range(K)])
    return centroids

# K-means algorithm for a specified number of iterations
def run_kmeans(X, initial_centroids, max_iters):
    K = initial_centroids.shape[0]
    centroids = initial_centroids
    for i in range(max_iters):
        idx = find_closest_centroids(X, centroids)
        centroids = compute_centroids(X, idx, K)
    return centroids, idx

# Initialize centroids randomly
def kmeans_init_centroids(X, K):
    ### YOUR CODE HERE

    initial_centroids = initialize_centroids(X, K)
    return initial_centroids

# Load the image
image = io.imread('exercise2_4/Fruit.png')
#image = resize(image, (256, 256))  # Resize for faster processing, if needed
#rows, cols, dims = image.shape

# Size of the image
img_size = image.shape

# Normalize image values in the range 0 - 1
### YOUR CODE HERE

image =  image / 255.0

# Reshape the image to be a Nx3 matrix (N = num of pixels)
X = image.reshape(img_size[0]*img_size[1], img_size[2])

# Perform K-means clustering
K = 10 #32   10   100
max_iters = 10

# Initialize the centroids randomly
initial_centroids = kmeans_init_centroids(X, K)

# Run K-Means
centroids, idx = run_kmeans(X, initial_centroids, max_iters)


# K-Means Image Compression
print('\nApplying K-Means to compress an image.\n')

# Find closest cluster members
idx = find_closest_centroids(X, centroids)

# Recover the image from the indices
X_recovered = centroids[idx]

# Reshape the recovered image into proper dimensions
X_recovered = X_recovered.reshape(img_size[0], img_size[1],img_size[2])

# Display the original image
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title('Original')

# Display compressed image side by side
plt.subplot(1, 2, 2)
plt.imshow(X_recovered)
plt.title(f'Compressed, with {K} colors.')

plt.show()



