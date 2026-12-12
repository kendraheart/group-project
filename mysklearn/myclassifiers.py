import math

class MySimpleLinearRegressionClassifier:
    """Represents a simple linear regression classifier that discretizes
        predictions from a simple linear regressor (see MySimpleLinearRegressor).

    Attributes:
        discretizer(function): a function that discretizes a numeric value into
            a string label. The function's signature is func(obj) -> obj
        regressor(MySimpleLinearRegressor): the underlying regression model that
            fits a line to x and y data

    Notes:
        Terminology: instance = sample = row and attribute = feature = column
    """

    def __init__(self, discretizer, regressor=None):
        """Initializer for MySimpleLinearClassifier.

        Args:
            discretizer(function): a function that discretizes a numeric value into
                a string label. The function's signature is func(obj) -> obj
            regressor(MySimpleLinearRegressor): the underlying regression model that
                fits a line to x and y data (None if to be created in fit())
        """
        self.discretizer = discretizer
        self.regressor = regressor

    # def fit(self, X_train, y_train):
    #     """Fits a simple linear regression line to X_train and y_train.

    #     Args:
    #         X_train(list of list of numeric vals): The list of training instances (samples).
    #             The shape of X_train is (n_train_samples, n_features)
    #         y_train(list of obj): The target y values (parallel to X_train)
    #             The shape of y_train is n_train_samples
    #     """
    #     if self.regressor is None:
    #         self.regressor = MySimpleLinearRegressor()
    #     self.regressor.fit(X_train, y_train)

    def predict(self, X_test):
        """Makes predictions for test samples in X_test by applying discretizer
            to the numeric predictions from regressor.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        predictions = self.regressor.predict(X_test)
        return [self.discretizer(value) for value in predictions]

class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): number of k neighbors
        X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples

    Notes:
        Loosely based on sklearn's KNeighborsClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
        Assumes data has been properly normalized before use.
    """
    def __init__(self, n_neighbors=3):
        """Initializer for MyKNeighborsClassifier.

        Args:
            n_neighbors(int): number of k neighbors
        """
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Fits a kNN classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since kNN is a lazy learning algorithm, this method just stores X_train and y_train
        """
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        """Determines the k closes neighbors of each test instance.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            distances(list of list of float): 2D list of k nearest neighbor distances
                for each instance in X_test
            neighbor_indices(list of list of int): 2D list of k nearest neighbor
                indices in X_train (parallel to distances)
        """
        all_distances = []
        all_indices = []

        test_index = 0
        while test_index < len(X_test):
            test_point = X_test[test_index]

            #to calc dist to each point:
            distances = []
            train_index = 0
            while train_index < len(self.X_train):
                train_point = self.X_train[train_index]

                #to calc euclidean dist
                sum = 0.0
                feature_index = 0
                while feature_index < len(test_point):
                    diff = test_point[feature_index] - train_point[feature_index]
                    sum += diff * diff
                    feature_index += 1
                dist = math.sqrt(sum)

                distances.append((dist, train_index))
                train_index += 1

            #to sort to select top k:
            distances.sort()

            k_distances = []
            k_indices = []
            k = 0
            while k < self.n_neighbors and k < len(distances):
                k_distances.append(distances[k][0])
                k_indices.append(distances[k][1])
                k += 1

            all_distances.append(k_distances)
            all_indices.append(k_indices)

            test_index += 1

        return all_distances, all_indices

    

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        kneighbors_result = self.kneighbors(X_test)
        distances = kneighbors_result[0]
        neighbor_indices = kneighbors_result[1]

        predictions = []

        i = 0
        while i < len(neighbor_indices):
            indices = neighbor_indices[i]

            neighbor_labels = []
            j = 0
            while j < len(indices):
                train_index = indices[j]
                label = self.y_train[train_index]
                neighbor_labels.append(label)
                j += 1

            counts = {}
            m = 0
            while m < len(neighbor_labels):
                label = neighbor_labels[m]
                if label not in counts:
                    counts[label] = 0
                counts[label] += 1
                m += 1

            most_common = None
            max = -1
            for label in counts:
                if counts[label] > max:
                    max = counts[label]
                    most_common = label

            predictions.append(most_common)
            i += 1

        return predictions

class MyDummyClassifier:
    """Represents a "dummy" classifier using the "most_frequent" strategy.
        The most_frequent strategy is a Zero-R classifier, meaning it ignores
        X_train and produces zero "rules" from it. Instead, it only uses
        y_train to see what the most frequent class label is. That is
        always the dummy classifier's prediction, regardless of X_test.

    Attributes:
        most_common_label(obj): whatever the most frequent class label in the
            y_train passed into fit()

    Notes:
        Loosely based on sklearn's DummyClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
    """
    def __init__(self):
        """Initializer for DummyClassifier.

        """
        self.most_common_label = None

    def fit(self, X_train, y_train):
        """Fits a dummy classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Zero-R only predicts the most frequent class label, this method
                only saves the most frequent class label.
        """
        counts = {}
        for label in y_train:
            if label not in counts:
                counts[label] = 0
            counts [label] += 1

        self.most_common_label = max(counts, key = counts.get)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        return [self.most_common_label for _ in X_test]

class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(YOU CHOOSE THE MOST APPROPRIATE TYPE): The prior probabilities computed for each
            label in the training set.
        conditionals(YOU CHOOSE THE MOST APPROPRIATE TYPE): The conditional probabilities computed for each
            attribute value/label pair in the training set.

    Notes:
        Loosely based on sklearn's Naive Bayes classifiers: https://scikit-learn.org/stable/modules/naive_bayes.html
        You may add additional instance attributes if you would like, just be sure to update this docstring
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyNaiveBayesClassifier.
        """
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Fits a Naive Bayes classifier to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples)
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Naive Bayes is an eager learning algorithm, this method computes the prior probabilities
                and the conditional probabilities for the training data.
            You are free to choose the most appropriate data structures for storing the priors
                and conditionals.
        """
        labels = []
        for label in y_train:
            if label not in labels:
                labels.append(label)

        #to count how many training instances belong to each label
        label_count = {}
        for label in labels:
            label_count[label] = y_train.count(label)

        #to calc prior probability for each label
        self.priors = {}
        for label in labels:
            self.priors[label] = label_count[label] / len(y_train)

        self.conditionals = {}

        #to calc conditional probability for each att
        for attribute_index in range(len(X_train[0])):
            values = []
            for instance in X_train:
                value = instance[attribute_index]
                if value not in values:
                    values.append(value)

            self.conditionals[attribute_index] = {}

            for value in values:
                self.conditionals[attribute_index][value] = {}

                for label in labels:
                    match_count = 0

                    #to count rows with both value and label
                    for row_index in range(len(X_train)):
                        if (X_train[row_index][attribute_index] == value and y_train[row_index] == label):
                            match_count += 1

                    #conditional prob = num of rows matching att value and label / total label rows
                    self.conditionals[attribute_index][value][label] = (
                        match_count / label_count[label]
                    )

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        predictions = [] 

        for instance in X_test:
            best_label = None
            highest_score = -1

            for label in self.priors:
                score = self.priors[label]

                #to multiply by each att's conditional prob
                for attribute_index in range(len(instance)):
                    value = instance[attribute_index]
                    probability = self.conditionals[attribute_index][value][label]
                    score = score * probability

                if score > highest_score:
                    highest_score = score
                    best_label = label

            predictions.append(best_label)
        return predictions
