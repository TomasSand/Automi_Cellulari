from sympy.utilities.iterables import multiset_permutations
import numpy as np
import cellpylib as cpl

sub_cond = []
for k in range(1, 20):
    zero = np.int_(np.zeros(k))
    one = np.int_(np.ones(20 - k))
    array_ = np.concatenate([zero, one])
    for p in multiset_permutations(array_):
        sub_cond.append(p)

sub_cond = np.array(sub_cond)

dataset_automata = []
for k in range(sub_cond.shape[0]):
    print(k)
    starting_rule = sub_cond[k]
    starting_rule = np.expand_dims(np.random.randint(0, 2, size=20), axis=0)
    cellular_automaton = cpl.evolve(starting_rule, timesteps=20, memoize=True,
                                    apply_rule=lambda n, c, t: cpl.nks_rule(n, 30),
                                    r=1)
    dataset_automata.append(cellular_automaton)

X = np.array(dataset_automata)
np.save('/Users/tommasocolafiglio/Desktop/Automi_Cellulari/dataset.npy', X)
