import cellpylib as cpl
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from importlib import reload
from sklearn.preprocessing import KBinsDiscretizer
import processing
from numpy import random

# starting_rule = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0])
data = np.load('test_data.npy')
reload(processing)
raw = processing.preprocessing(data)
features = processing.extract_band(raw)
est = est = KBinsDiscretizer(n_bins=2, encode='ordinal', strategy='uniform')
est.fit(features)
X = est.transform(features)
starting_rule = X.flatten()
starting_rule_2 = random.permutation(starting_rule).T
starting_rule = np.expand_dims(starting_rule, axis=0)
starting_rule_2 = np.expand_dims(starting_rule_2, axis=0)

cellular_automaton_1 = cpl.evolve(starting_rule, timesteps=100, memoize=True,
                                  apply_rule=lambda n, c, t: cpl.nks_rule(n, 30),
                                  r=1)
# cpl.plot(cellular_automaton_1)

cellular_automaton_2 = cpl.evolve(starting_rule_2, timesteps=100, memoize=True,
                                  apply_rule=lambda n, c, t: cpl.nks_rule(n, 30),
                                  r=1)
# cpl.plot(cellular_automaton_2)

X = np.concatenate([cellular_automaton_1, cellular_automaton_2], axis=0)
y = np.concatenate([np.zeros(len(cellular_automaton_1)), np.ones_like(np.ones(len(cellular_automaton_2)))])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(verbose=3, random_state=42)

# Definisco i parametri della griglia di ricerca
param_grid = {'n_estimators': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              'max_depth': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],}

# Crea l'oggetto GridSearchCV
grid_search = GridSearchCV(model, param_grid, cv=3, verbose=3, return_train_score=True)

# Esegue la ricerca sulla griglia sui dati di addestramento
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_()
print(grid_search.score(X_test, y_test))
