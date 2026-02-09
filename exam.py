# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.16.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # Programming in Python
# ## Exam: February 11, 2025
#
#
# You can solve the exercises below by using standard Python 3.12 libraries, NumPy, Matplotlib, Pandas, PyMC.
# You can browse the documentation: [Python](https://docs.python.org/3.12/), [NumPy](https://numpy.org/doc/1.26/index.html), [Matplotlib](https://matplotlib.org/3.10.0/users/index.html), [Pandas](https://pandas.pydata.org/pandas-docs/version/2.2/index.html), [PyMC](https://www.pymc.io/projects/docs/en/stable/api.html).
# You can also look at the [slides](https://homes.di.unimi.it/monga/lucidi2425/pyqb00.pdf) or your code on [GitHub](https://github.com).
#
# **It is forbidden to communicate with others or "ask questions" online (i.e., stackoverflow is ok if the answer is already there, but you cannot ask a new question or use ChatGPT and similar products)**
#
# To test examples in docstrings use
#
# ```python
# import doctest
# doctest.testmod()
# ```

import numpy as np   # type: ignore
import pandas as pd  # type: ignore
import matplotlib.pyplot as plt # type: ignore
import pymc as pm   # type: ignore

# ### Exercise 1 (max 3 points)
#
# Plot a bidimensional grid 51x51 of dots. Your picture should be similar to the following (the color is not important):
#
# ![grid](grid.png)
#
import numpy as np
import matplotlib.pyplot as plt

# coordinate
x = np.arange(51)
y = np.arange(51)
X, Y = np.meshgrid(x, y)

plt.figure(figsize=(6,6))
plt.scatter(X, Y, s=5)
plt.title("Grid 51x51")
plt.show()

pass

# ### Exercise 2 (max 5 points)
#
# On the grid defined in Exercise 1, compute 5 random walks, starting in the central dot, going on for 50 steps of 1 in the horizontal (left or right), vertical (up or down) or diagonal (i.e. a step of 1 in both the horizontal and vertical directions). If a walk reaches the end of the grid, it starts again on the opposite side: in other words, on a line of dots to the left of the leftmost dot there is the rightmost one; same for all the directions.
def random_walk(n_steps=50, grid_size=51):
    x, y = grid_size//2, grid_size//2
    path = [(x, y)]
    
    steps = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    
    for _ in range(n_steps):
        dx, dy = steps[np.random.randint(len(steps))]
        x = (x + dx) % grid_size
        y = (y + dy) % grid_size
        path.append((x, y))
    
    return path

walks = [random_walk() for _ in range(5)]

pass

# ### Exercise 3 (max 4 points)
#
# Plot the walks computed in Exercise 2.
plt.figure(figsize=(6,6))
plt.scatter(X, Y, s=3, color="lightgray")

for walk in walks:
    xs = [p[0] for p in walk]
    ys = [p[1] for p in walk]
    plt.plot(xs, ys)

plt.title("5 Random Walks on Grid")
plt.show()

pass

# ### Exercise 4 (max 7 points)
#
# Define a function that takes two random walks, described by the coordinates of the traversed dots, and computes a new one. The resulting walk:
# 1. the first step is taken from the first path
# 2. the second step is the first step of the second path applied on the current position resulting after 1.
# 3. the next steps are computed in the same way alternating steps from the first and the second path; if one path is shorter, when it finishes the next steps come from the remaining part of the longer path
#
# For example: if the two walks are `[(0,0), (1,1), (1,2), (1,3)]` and `[(1,0), (0,1)]`, 
# the resulting walk is `[(0,0), (-1,1), (0,2), (0,3), (0,4)]`
#
#
# To get the full marks, you should declare correctly the type hints and add a doctest string.
from typing import List, Tuple

def merge_walks(w1: List[Tuple[int,int]], 
                w2: List[Tuple[int,int]]) -> List[Tuple[int,int]]:
    """
    Merge two random walks alternating steps.

    >>> merge_walks([(0,0),(1,1),(1,2),(1,3)], [(1,0),(0,1)])
    [(0, 0), (-1, 1), (0, 2), (0, 3), (0, 4)]
    """
    
    def deltas(w):
        #w[i][0] = coordinata di x    w[i][1]= coordinata di y
        return [(w[i][0]-w[i-1][0], w[i][1]-w[i-1][1]) for i in range(1,len(w))]
    
    d1 = deltas(w1)
    d2 = deltas(w2)
    
    result = [w1[0]]
    x, y = w1[0]
    
    i = j = 0
    turn = 0
    
    while i < len(d1) or j < len(d2):
        if turn % 2 == 0 and i < len(d1):
            dx, dy = d1[i]
            i += 1
        elif turn % 2 == 1 and j < len(d2):
            dx, dy = d2[j]
            j += 1
        elif i < len(d1):
            dx, dy = d1[i]
            i += 1
        else:
            dx, dy = d2[j]
            j += 1
        
        x += dx
        y += dy
        result.append((x,y))
        turn += 1
    
    return result

pass

# ### Exercise 5 (max 1 points)
#
# Load the data contained in the file `iris.csv` in a Pandas DataFrame.
df = pd.read_csv("iris.csv")
df.head()

pass

# ### Exercise 6 (max 2 points)
#
#
# Add to the dataframe two columns for the ratio between petal width and sepal width, and petal length and sepal length.
df["ratio_width"] = df["petal_width"] / df["sepal_width"]
df["ratio_length"] = df["petal_length"] / df["sepal_length"]

pass

# ### Exercise 7 (max 6 points)
#
# Make a figure with two plots, on the left plot the three histograms (use different colors) of the width ratios computed in Exercise 6 for each iris class, on the right plot the three histograms of the length ratios.
species = df["species"].unique()

fig, axes = plt.subplots(1, 2, figsize=(12,5))

for sp in species:
    subset = df[df["species"] == sp]
    axes[0].hist(subset["ratio_width"], alpha=0.5, label=sp)
    axes[1].hist(subset["ratio_length"], alpha=0.5, label=sp)

axes[0].set_title("Width ratio")
axes[1].set_title("Length ratio")
for ax in axes:
    ax.legend()

plt.show()

pass

# ### Exercise 8 (max 5 points)
#
# Consider this statistical model: the sepal width of Iris-setosa is normally distributed, with an unknown mean, and an unknown standard deviation. Your *a priori* estimation for both distribution is an exponential distribution with $\lambda=1$. Use PyMC to sample the posterior distributions after having seen the actual values for Iris-setosa. Plot the results, then print the mean and the standard deviation of the observed sample in your dataset.
setosa = df[df["species"]=="Iris-setosa"]["sepal_width"].values

with pm.Model() as model:
    mu = pm.Exponential("mu", 1)
    sigma = pm.Exponential("sigma", 1)
    
    obs = pm.Normal("obs", mu=mu, sigma=sigma, observed=setosa)
    
    trace = pm.sample(1000, tune=1000)

pm.plot_posterior(trace)
plt.show()

pass
