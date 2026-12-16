import math
import numpy as np
from mysklearn import myutils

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


# need decision trees to make random forest, modified for forest 


class MyDecisionTreeClassifier:
    """Represents a decision tree classifier. 

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self, F=None):
        """Initializer for MyDecisionTreeClassifier.
        """
        self.X_train = None
        self.y_train = None
        self.tree = None
        self.F = F

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.X_train = X_train
        self.y_train = y_train

        train = [X_train[i] + [y_train[i]] for i in range(len(X_train))]
        n_features = len(X_train[0])
        header = ["att" + str(i) for i in range(n_features)]
        attribute_domains = myutils.get_attribute_dom(X_train, header)
        available_attributes = header.copy()

        self.tree = myutils.tdidt(train, available_attributes, header, attribute_domains, len(train), self.F)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        header = ["att" + str(i) for i in range(len(self.X_train[0]))]

        default_label = myutils.majority_vote(self.y_train)
        y_predicted = []
        for instance in X_test:
            label = myutils.tdidt_predict(self.tree, instance, header)
            y_predicted.append(default_label if label is None else label)
        return y_predicted

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        rules = []
        myutils.collect_rules(self.tree, [], rules)
        for conditions, label in rules:
            parts = []
            for att, val in conditions:
                if attribute_names is not None:
                    att = attribute_names[int(att[3:])]
                parts.append(str(att) + " == " + str(val))
            print("IF " + " AND ".join(parts) + " THEN " + class_name + " = " + str(label))

    """ 
    def visualize_tree(self, dot_fname, pdf_fname, attribute_names=None):
    """"""BONUS: Visualizes a tree via the open source Graphviz graph visualization package and
        its DOT graph language (produces .dot and .pdf files).

        Args:
            dot_fname(str): The name of the .dot output file.
            pdf_fname(str): The name of the .pdf output file generated from the .dot file.
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).

        Notes:
            Graphviz: https://graphviz.org/
            DOT language: https://graphviz.org/doc/info/lang.html
            You will need to install graphviz in the Docker container as shown in class to complete this method.
        """
    """
        lines = ["graph g {"]
        counter = [0]

        def new_id():
            counter[0] += 1
            return "n" + str(counter[0])
        
        def add_node(subtree):
            node_id = new_id()
            if subtree[0] == "Leaf":
                label = str(subtree[1]) + "(" + str(subtree[2]) + "/" + str(subtree[3]) + ")" 
                lines.append("  " + node_id + ' [label="' + label + '", shape=ellipse];')
                return node_id
            att = subtree[1]
            if attribute_names is not None:
                att = attribute_names[int(att[3:])]
            lines.append("  "+ node_id + ' [label="' + str(att) + '", shape=box];')
            for value_subtree in subtree[2: ]: 
                child_id = add_node(value_subtree[2])
                lines.append("  " + node_id + " -- " + child_id + ' [label="' + str(value_subtree[1]) + '"];')
            return node_id
        

        add_node(self.tree)
        lines.append("}")
        with open (dot_fname, "w") as file:
            file.write("\n".join(lines) + "\n")
        subprocess.run(["dot", "-Tpdf", dot_fname, "-o", pdf_fname], check=True)
    """


class MyRandomForestClassifier:
    """Creates a random forest classifier which is built from decision trees, minorly modified
    implementation from previous PA 

    """

    def __init__(self, N, M, F, random_state=None):
        if M > N:
            raise ValueError("M is required to be greater than N or equal")
        self.N = N
        self.M = M
        self.F = F
        self.random_state = random_state
        self.trees = []
        self.validation_acc = []

    def fit(self, X_train, y_train):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        n = len(X_train)
        s_trees = []

        for _ in range(self.N):
            sample_idx = [np.random.randint(0,n) for _ in range(n)]
            for_testing = set(sample_idx)
            for_validation = [ i for i in range(n) if i not in for_testing]

            X_sample = [X_train[i] for i in sample_idx]
            y_sample = [y_train[i] for i in sample_idx]
            X_val = [X_train[i] for i in for_validation]
            y_val = [y_train[i] for i in for_validation]

            tree = MyDecisionTreeClassifier(F=self.F)
            tree.fit(X_sample, y_sample)

            if len(X_val) > 0:
                y_pred = tree.predict(X_val)
                correct = sum(1 for p, t in zip(y_pred, y_val) if p == t)
                accuracy = correct / len(y_val)
            else:
                accuracy = 0.0
            s_trees.append((accuracy, tree))

        s_trees.sort(key=lambda pair: pair[0], reverse=True)
        top = s_trees[:self.M]
        self.trees = [tree for _, tree in s_trees[:self.M]]
        self.validation_acc = [acc for acc, _ in top]

    def predict(self, X_test):
        predictions = [tree.predict(X_test) for tree in self.trees]
        y_predicted = []
        for i in range(len(X_test)):
            votes = [prediction[i] for prediction in predictions]
            y_predicted.append(myutils.majority_vote(votes))
        return y_predicted
        