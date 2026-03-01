import numpy as np
import matplotlib.pyplot as plt

#Data
ω1 = np.array([
    [0.1, 1.1],
    [6.8, 7.1],
    [-3.5, -4.1],
    [2, 2.7],
    [4.1, 2.8],
    [3.1, 5],
    [-0.8, -1.3],
    [0.9, 1.2],
    [5, 6.4],
    [3.9, 4]
])
ω2 = np.array([
    [7.1, 4.2],
    [-1.4, -4.3],
    [4.5, 0],
    [6.3, 1.6],
    [4.2, 1.9],
    [1.4, -3.2],
    [2.4, -4],
    [2.5, -6.1],
    [8.4, 3.7],
    [4.1, -2.2]
])
ω3 = np.array([
    [-3, -2.9],
    [0.5, 8.7],
    [2.9, 2.1],
    [-0.1, 5.2],
    [-4, 2.2],
    [-1.3, 3.7],
    [-3.4, 6.2],
    [-4.1, 3.4],
    [-5.1, 1.6],
    [1.9, 5.1]
])
ω4 = np.array([
    [-2, -8.4],
    [-8.9, 0.2],
    [-4.2, -7.7],
    [-8.5, -3.2],
    [-6.7, -4],
    [-0.5, -9.2],
    [-5.3, -6.7],
    [-8.7, -6.4],
    [-7.1, -9.7],
    [-8, -6.3]
])

classes = {
    'ω1': ω1,
    'ω2': ω2,
    'ω3': ω3,
    'ω4': ω4
}

#Plotting all the classes
def plot_samples(classes):
    colors = ['r', 'g', 'b', 'y']
    for i, (cls, samples) in enumerate(classes.items()):
        plt.scatter(samples[:, 0], samples[:, 1], c=colors[i], label=cls)
    plt.legend()
    plt.title('Samples from all classes')
    plt.show()

# Plotting classes and decision boundary
def plot_samples_and_boundary(class1, class2, boundary, label):
    plt.scatter(class1[:, 0], class1[:, 1], c='r', label='Class 1')
    plt.scatter(class2[:, 0], class2[:, 1], c='g', label='Class 2')

    x_vals = np.linspace(-10, 10, 200)
    y_vals = -(boundary[1] * x_vals + boundary[0]) / boundary[2]
    plt.plot(x_vals, y_vals, label=f'Decision Boundary {label}')

    plt.legend()
    plt.title(f'Samples and Decision Boundary {label}')
    plt.show()

# Batch Perceptron
def perceptron(X, y, rho, max_iter = 20000):
    n_samples, n_features = X.shape
    w = np.zeros(n_features + 1) # Initializing the weights including bias term
    iter_count = 0

    X = np.hstack((np.ones((n_samples, 1)), X))

    for _ in range(max_iter):
        iter_count += 1
        misclassified = 0
        gradient = np.zeros(n_features + 1)

        for i in range(n_samples):
            if (np.dot(X[i], w) * y[i]) <= 0:
                gradient -= y[i] * X[i]
                misclassified += 1

        if misclassified == 0:
            break

        w -= rho * gradient
    return w, iter_count


# Apply Perceptron to different classes
def apply_perceptron(class1, class2,label,rho):
    X = np.vstack((class1, class2))
    y = np.hstack((np.ones(class1.shape[0]), -np.ones(class2.shape[0])))
    w, iters = perceptron(X, y,rho)
    return (w, label), iters

# Plot all samples
plot_samples(classes)

# Classify pairs of classes
(w1_w2, label1), iters1 = apply_perceptron(classes['ω1'], classes['ω2'], 'ω1 vs ω2', 0.01)
(w2_w3, label2), iters2 = apply_perceptron(classes['ω2'], classes['ω3'], 'ω2 vs ω3', 0.05)
(w3_w4, label3), iters3 = apply_perceptron(classes['ω3'], classes['ω4'], 'ω3 vs ω4', 0.05)

# Plot samples and decision boundaries separately
plot_samples_and_boundary(classes['ω1'], classes['ω2'], w1_w2, label1)
plot_samples_and_boundary(classes['ω2'], classes['ω3'], w2_w3, label2)
plot_samples_and_boundary(classes['ω3'], classes['ω4'], w3_w4, label3)

print(f'ω1 vs ω2: Weights: {w1_w2}, Iterations: {iters1}')
print(f'ω2 vs ω3: Weights: {w2_w3}, Iterations: {iters2}')
print(f'ω3 vs ω4: Weights: {w3_w4}, Iterations: {iters3}')
