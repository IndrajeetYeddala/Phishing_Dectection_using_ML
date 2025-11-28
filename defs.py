from textblob import TextBlob
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import warnings

def versiontuple(v):
    return tuple(map(int, (v.split("."))))

def plot_decision_regions(X, y, classifier, test_idx=None, resolution=0.02):
    # setup marker generator and color map
    markers = ('s', 'x', 'o', '^', 'v')
    colors = ['red', 'blue', 'lightgreen', 'gray', 'cyan']  # List of color names
    cmap = ListedColormap(colors[:len(np.unique(y))])

    # plot the decision surface
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
                           np.arange(x2_min, x2_max, resolution))
    Z = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    Z = Z.reshape(xx1.shape)
    plt.contourf(xx1, xx2, Z, alpha=0.4, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    # Loop through each class and plot the decision regions
    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y == cl, 0], y=X[y == cl, 1],
                    alpha=0.8, color=cmap(idx),  # Ensure the color is valid
                    marker=markers[idx], label=cl)  # Label each class

    # highlight test samples
    if test_idx:
        # plot all samples
        if not versiontuple(np.__version__) >= versiontuple('1.9.0'):
            X_test, y_test = X[list(test_idx), :], y[list(test_idx)]
            warnings.warn('Please update to NumPy 1.9.0 or newer')
        else:
            X_test, y_test = X[test_idx, :], y[test_idx]

        # Updated the 'c' argument to 'facecolors' and 'edgecolors'
        plt.scatter(X_test[:, 0],
                    X_test[:, 1],
                    facecolors='none',  # Transparent fill
                    edgecolors='black',  # Black edge for test points
                    alpha=1.0,
                    linewidths=1,
                    marker='o',
                    s=55, label='test set')

from textblob import Word

def get_lemmas(text):
    words = text.split()
    lemmas = [Word(word).lemmatize() for word in words]
    return lemmas

