import numpy as np
from scipy import stats

from mysklearn.myclassifiers import MyRandomForestClassifier, MyDecisionTreeClassifier

X_interview = [
    ["Senior", "Java", "no", "no"],
    ["Senior", "Java", "no", "yes"],
    ["Mid", "Python", "no", "no"],
    ["Junior", "Python", "no", "no"],
    ["Junior", "R", "yes", "no"],
    ["Junior", "R", "yes", "yes"],
    ["Mid", "R", "yes", "yes"],
    ["Senior", "Python", "no", "no"],
    ["Senior", "R", "yes", "no"],
    ["Junior", "Python", "yes", "no"],
    ["Senior", "Python", "yes", "yes"],
    ["Mid", "Python", "no", "yes"],
    ["Mid", "Java", "yes", "no"],
    ["Junior", "Python", "no", "yes"]
]
y_interview = ["False", "False", "True", "True", "True", "False", "True",
               "False", "True", "True", "True", "True", "True", "False"]

X_test_interview = [
    ["Junior", "Java", "yes", "no"],
    ["Junior", "Java", "yes", "yes"],
    ["Mid", "R", "no", "no"],
    ["Senior", "Python", "yes", "no"]
]

def leaf_t(label):
    tree = MyDecisionTreeClassifier()
    tree.X_train = X_interview
    tree.y_train = y_interview
    tree.tree = ["Leaf", label, 1, 1]
    return tree

def test_random_forest_init():
    rf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    assert rf.N == 20
    assert rf.M == 7 
    assert rf.F == 2
    assert rf.random_state == 0
    assert rf.tree == []

def test_random_forest_fit_keeps_M():
    rf = MyRandomForestClassifier(N=20, M =7, F= 2, random_state=0)
    rf.fit(X_interview, y_interview)
    assert len(rf.tree) == 7

def test_random_forest_decision_trees():
    rf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf.fit(X_interview, y_interview)
    for tree in rf.tree:
        assert isinstance(tree, MyDecisionTreeClassifier)
        assert tree.F == 2
        assert tree.tree[0] in ("Attribute", "Leaf")
        if tree.tree[0] == "Attribute":
            assert tree.tree[1] in ["att0", "att1", "att2", "att3"]

def test_random_forest_fit_trees_differ():
    rf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf.fit(X_interview, y_interview)
    distinct = {str(tree.tree) for tree in rf.tree}
    assert len(distinct) > 1

def test_random_forest_reproducible():
    rf1 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf1.fit(X_interview, y_interview)
    rf2 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf2.fit(X_interview, y_interview)
    assert [t.tree for t in rf1.tree] == [t.tree for t in rf2.tree]

def test_random_forest_predict_votes_majority():
    rf = MyRandomForestClassifier(N=3, M=3, F=2)
    rf.tree = [leaf_t("True"), leaf_t("True"), leaf_t("False")]
    assert rf.predict(X_test_interview[:2]) == ["True", "True"]
    rf.tree = [leaf_t("False"), leaf_t("True"), leaf_t("False")]
    assert rf.predict(X_test_interview[:2]) == ["False", "False"]

def test_random_forest_predict_output():
    rf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf.fit(X_interview, y_interview)
    y_pred = rf.predict(X_test_interview)
    assert len(y_pred) == len(X_test_interview)
    assert all(label in ("True", "False") for label in y_pred)

def test_random_forest_predict_repro():
    rf1 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf1.fit(X_interview, y_interview)
    rf2 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf2.fit(X_interview, y_interview)
    assert rf1.predict(X_test_interview) == rf2.predict(X_test_interview)

def test_random_forest_predict_accuracy():
    rf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=0)
    rf.fit(X_interview, y_interview)
    y_pred = rf.predict(X_interview)
    accuracy = sum(p == t for p, t in zip(y_pred, y_interview)) / len(y_interview)
    assert accuracy >= 0.7
