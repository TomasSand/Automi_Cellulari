import cellpylib as cpl
import numpy as np

initial = np.array([[100]])

def activity_rule(n, c, t):
    n = n[1]
    if n % 2 == 0:
        # number is even
        return n / 2
    else:
        return 3*n + 1

cellular_automaton = cpl.evolve(initial, apply_rule=activity_rule,
                                timesteps=lambda ca, t: True if ca[-1][0] != 1 else False)

print([i[0] for i in cellular_automaton])

initial = np.array([[101]])

def activity_rule(n, c, t):
    n = n[1]
    if n % 2 == 0:
        # number is even
        return n / 2
    else:
        return 3*n + 1

cellular_automaton_2 = cpl.evolve(initial, apply_rule=activity_rule,
                                timesteps=lambda ca, t: True if ca[-1][0] != 1 else False)


print([i[0] for i in cellular_automaton_2])

import matplotlib.pyplot as plt
plt.cla()
plt.scatter(cellular_automaton[:, 0], cellular_automaton[:, 0])
plt.show()




import numpy as np
from sklearn.cluster import DBSCAN
from sklearn import metrics

X = np.concatenate([cellular_automaton, cellular_automaton_2], axis=1)

import matplotlib.pyplot as plt
plt.cla()
plt.scatter(X[:, 0], X[:, 1])
plt.show()

db = DBSCAN(eps=0.1, min_samples=1).fit(X)
labels = db.labels_

# Number of clusters in labels, ignoring noise if present.
n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
n_noise_ = list(labels).count(-1)

print("Estimated number of clusters: %d" % n_clusters_)
print("Estimated number of noise points: %d" % n_noise_)