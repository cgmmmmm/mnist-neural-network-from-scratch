import numpy as np
from sklearn.datasets import fetch_openml

# function to load mnist dataset
# X is 70K handwritten digit images, y is 70K answers to corresponding images
# 60K training images and labels, 10k testing images and labels
def load_mnist():
    print("Loading MNIST...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    X = mnist.data / 255.0          # normalize pixel values from 0-255 to 0-1
    y = mnist.target.astype(int)    # convert labels from string to int

    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    return X_train, y_train, X_test, y_test


# execute when this file is ran, ignored otherwise
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    print("Training images shape:", X_train.shape)
    print("Training labels shape:", y_train.shape)