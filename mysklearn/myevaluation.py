import numpy as np
import random

def train_test_split(X, y, test_size=0.33, random_state=None, shuffle=True):
    """Split dataset into train and test sets based on a test set size.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X)
            The shape of y is n_samples
        test_size(float or int): float for proportion of dataset to be in test set (e.g. 0.33 for a 2:1 split)
            or int for absolute number of instances to be in test set (e.g. 5 for 5 instances in test set)
        random_state(int): integer used for seeding a random number generator for reproducible results
            Use random_state to seed your random number generator
                you can use the math module or use numpy for your generator
                choose one and consistently use that generator throughout your code
        shuffle(bool): whether or not to randomize the order of the instances before splitting
            Shuffle the rows in X and y before splitting and be sure to maintain the parallel order of X and y!!

    Returns:
        X_train(list of list of obj): The list of training samples
        X_test(list of list of obj): The list of testing samples
        y_train(list of obj): The list of target y values for training (parallel to X_train)
        y_test(list of obj): The list of target y values for testing (parallel to X_test)

    Note:
        Loosely based on sklearn's train_test_split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
    """
    #total sample size
    n_samples = len(X)

    #to calculate test sample size:
    if isinstance(test_size, float):
        n_test = int(np.ceil(test_size * n_samples)) #if size is decimal
    else:
        n_test = int(test_size)

    #to calculate train sample size:
    n_train = n_samples - n_test

    index = list(range(n_samples))

    if shuffle:
        shuffle = random.Random(random_state)
        shuffle.shuffle(index)

    #to split into train and test:
    test = index[n_train:]
    train = index[:n_train]
    
    #to return lists:
    X_train = [X[i] for i in train]
    X_test = [X[i] for i in test]
    y_train = [y[i] for i in train]
    y_test = [y[i] for i in test]

    return X_train, X_test, y_train, y_test

def kfold_split(X, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into cross validation folds.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        The first n_samples % n_splits folds have size n_samples // n_splits + 1,
            other folds have size n_samples // n_splits, where n_samples is the number of samples
            (e.g. 11 samples and 4 splits, the sizes of the 4 folds are 3, 3, 3, 2 samples)
        Loosely based on sklearn's KFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html
    """
    n_samples = len(X)

    index = list(range(n_samples))

    if shuffle:
        shuffle = random.Random(random_state)
        shuffle.shuffle(index)

    base_size = n_samples // n_splits
    remainder = n_samples % n_splits 

    #to split into folds
    folds = []
    start = 0
    for i in range(n_splits):
        if (i < remainder):
            fold_size = base_size + 1
        else:
            fold_size = base_size

        end = start + fold_size

        test = index[start:end]
        train = index[:start] + index[end:]

        folds.append((train, test))
        start = end

    return folds

#to do random forest in notebook
def stratified_kfold_split(X, y, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into stratified cross validation folds.

    Args:
        X(list of list of obj): The list of instances (samples).
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X).
            The shape of y is n_samples
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        Loosely based on sklearn's StratifiedKFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html#sklearn.model_selection.StratifiedKFold
    """
    n_samples = len(X)


    order = list(range(n_samples))
    if shuffle: 
        if random_state is not None:
            np.random.seed(random_state)
        order = [int(i) for i in np.random.permutation(n_samples)]

    groups = {}
    for i in order:
        groups.setdefault(y[i], []).append(i)


    test_folds = [[] for _ in range(n_splits)]
    counter = 0
    for label in groups: 
        for idx in groups[label]:
            test_folds[counter % n_splits].append(idx)
            counter += 1

    folds = []
    for fold_i in range(n_splits):
        test_idx = sorted(test_folds[fold_i])
        test_set = set(test_idx)
        train_idx = [ i for i in range(n_samples) if i not in test_set]
        folds.append((train_idx, test_idx))
    return folds

def cross_val_predict(X, y, classifier, n_splits=10, random_state=None, shuffle=True): 

    folds = kfold_split(X, n_splits=n_splits, random_state=random_state, shuffle=shuffle)
    
    y_true_all = []
    y_pred_all = []
    
    for train_idx, test_idx in folds:
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test = [X[i] for i in test_idx]
        y_test = [y[i] for i in test_idx]
        
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)
        
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
    
    mean_accuracy = accuracy_score(y_true_all, y_pred_all, normalize=True)
    mean_error_rate = 1.0 - mean_accuracy
    
    return y_true_all, y_pred_all, mean_accuracy, mean_error_rate

# BONUS function
def stratified_kfold_split(X, y, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into stratified cross validation folds.

    Args:
        X(list of list of obj): The list of instances (samples).
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X).
            The shape of y is n_samples
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        Loosely based on sklearn's StratifiedKFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html#sklearn.model_selection.StratifiedKFold
    """
    return [] # TODO: (BONUS) fix this

def bootstrap_sample(X, y=None, n_samples=None, random_state=None):
    """Split dataset into bootstrapped training set and out of bag test set.

    Args:
        X(list of list of obj): The list of samples
        y(list of obj): The target y values (parallel to X)
            Default is None (in this case, the calling code only wants to sample X)
        n_samples(int): Number of samples to generate. If left to None (default) this is automatically
            set to the first dimension of X.
        random_state(int): integer used for seeding a random number generator for reproducible results

    Returns:
        X_sample(list of list of obj): The list of samples
        X_out_of_bag(list of list of obj): The list of "out of bag" samples (e.g. left-over samples)
        y_sample(list of obj): The list of target y values sampled (parallel to X_sample)
            None if y is None
        y_out_of_bag(list of obj): The list of target y values "out of bag" (parallel to X_out_of_bag)
            None if y is None
    Notes:
        Loosely based on sklearn's resample():
            https://scikit-learn.org/stable/modules/generated/sklearn.utils.resample.html
        Sample indexes of X with replacement, then build X_sample and X_out_of_bag
            as lists of instances using sampled indexes (use same indexes to build
            y_sample and y_out_of_bag)
    """
    n = len(X)

    if (n_samples == None):
        n_samples = n

    index = list(range(n))

    #to shuffle
    shuffle = random.Random(random_state)

    samples = shuffle.choices(index, k=n_samples)

    in_bag_index = samples

    sampled = set(samples)
    out_of_bag_index = []
    for i in index:
        if i not in sampled:
            out_of_bag_index.append(i)

    X_sample = [X[i] for i in in_bag_index]
    X_out_of_bag = [X[i] for i in out_of_bag_index]

    if y is not None:
        y_sample = [y[i] for i in in_bag_index]
        y_out_of_bag = [y[i] for i in out_of_bag_index]
    else:
        y_sample = None
        y_out_of_bag = None

    return X_sample, X_out_of_bag, y_sample, y_out_of_bag 

def bootstrap_method(X, y, classifier, k=10, random_state=None):
    
    accuracy = []
    error_rates = []
    
    for i in range(k):
        
        X_sample, X_oob, y_sample, y_oob = bootstrap_sample(X, y, random_state=None)
        
        classifier.fit(X_sample, y_sample)
        y_pred = classifier.predict(X_oob)
        
        acc = accuracy_score(y_oob, y_pred, normalize=True)
        accuracy.append(acc)
        error_rates.append(1.0 - acc)
    
    mean_accuracy = sum(accuracy) / len(accuracy)
    mean_error_rate = sum(error_rates) / len(error_rates)
    
    return mean_accuracy, mean_error_rate

def confusion_matrix(y_true, y_pred, labels):
    """Compute confusion matrix to evaluate the accuracy of a classification.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of str): The list of all possible target y labels used to index the matrix

    Returns:
        matrix(list of list of int): Confusion matrix whose i-th row and j-th column entry
            indicates the number of samples with true label being i-th class
            and predicted label being j-th class

    Notes:
        Loosely based on sklearn's confusion_matrix():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    """
    #to map labels to its row/column index:
    label_index = {}
    for i in range(len(labels)):
        label_index[labels[i]] = i

    #to initialize matrix
    n = len(labels)
    matrix = []
    for row in range(n):
        row = []
        for col in range(n):
            row.append(0)
        matrix.append(row)

    #to fill matrix
    for i in range(len(y_true)):
        true_val = y_true[i]
        predicted_val = y_pred[i]

        row = label_index[true_val]
        col = label_index[predicted_val]

        current = matrix[row][col]
        matrix[row][col] = current + 1

    return matrix

def accuracy_score(y_true, y_pred, normalize=True):
    """Compute the classification prediction accuracy score.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        normalize(bool): If False, return the number of correctly classified samples.
            Otherwise, return the fraction of correctly classified samples.

    Returns:
        score(float): If normalize == True, return the fraction of correctly classified samples (float),
            else returns the number of correctly classified samples (int).

    Notes:
        Loosely based on sklearn's accuracy_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
    """
    #to count correct predictions
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct = correct + 1

    if normalize:
        return correct / len(y_true)
    else:
        return correct



def binary_precision_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the precision (for binary classification). The precision is the ratio tp / (tp + fp)
        where tp is the number of true positives and fp the number of false positives.
        The precision is intuitively the ability of the classifier not to label as
        positive a sample that is negative. The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        precision(float): Precision of the positive class

    Notes:
        Loosely based on sklearn's precision_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html
    """
    #to default to the unique values in y_true
    if labels is None:
        labels = []
        for label in y_true:
            if label not in labels:
                labels.append(label)

    #to default to the first label in labels
    if pos_label is None:
        pos_label = labels[0]

    true_positives = 0
    false_positives = 0

    for index in range(len(y_true)):
        if y_pred[index] == pos_label:
            if y_true[index] == pos_label:
                true_positives += 1
            else:
                false_positives += 1

    total_pos_predictions = true_positives + false_positives

    if total_pos_predictions == 0:
        return 0.0

    #precision = true positives / (true positives + false positives)
    #out of the instances predicted as positive, how many were actually positive
    return true_positives / total_pos_predictions

def binary_recall_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the recall (for binary classification). The recall is the ratio tp / (tp + fn) where tp is
        the number of true positives and fn the number of false negatives.
        The recall is intuitively the ability of the classifier to find all the positive samples.
        The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        recall(float): Recall of the positive class

    Notes:
        Loosely based on sklearn's recall_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html
    """
    #to default to the unique values in y_true
    if labels is None:
        labels = []
        for label in y_true:
            if label not in labels:
                labels.append(label)
    
    #to default to the first label in labels
    if pos_label is None:
        pos_label = labels[0]
    
    true_positives = 0
    false_negatives = 0
    
    for index in range(len(y_true)):
        if y_true[index] == pos_label:
            if y_pred[index] == pos_label:
                true_positives += 1
            else:
                false_negatives += 1
    
    total_positives = true_positives + false_negatives
    
    if total_positives == 0:
        return 0.0

    #recall = true positives / true positives + false negatives
    return true_positives / total_positives

def binary_f1_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the F1 score (for binary classification), also known as balanced F-score or F-measure.
        The F1 score can be interpreted as a harmonic mean of the precision and recall,
        where an F1 score reaches its best value at 1 and worst score at 0.
        The relative contribution of precision and recall to the F1 score are equal.
        The formula for the F1 score is: F1 = 2 * (precision * recall) / (precision + recall)

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        f1(float): F1 score of the positive class

    Notes:
        Loosely based on sklearn's f1_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
    """
    precision = binary_precision_score(y_true, y_pred, labels=labels, pos_label=pos_label)
    recall = binary_recall_score(y_true, y_pred, labels=labels, pos_label=pos_label)

    total = precision + recall

    if total == 0:
        return 0.0

    f1_score = 2 * precision * recall / total

    return f1_score
