import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    n = len(feature_vector)

    order = np.argsort(feature_vector, kind="stable")
    f_sorted = feature_vector[order]
    t_sorted = (target_vector[order] == 1).astype(float)

    cut = np.flatnonzero(f_sorted[1:] != f_sorted[:-1])
    if min_samples_leaf > 1:
        n_left_all = cut + 1
        cut = cut[(n_left_all >= min_samples_leaf) & (n - n_left_all >= min_samples_leaf)]

    if cut.size == 0:
        return np.array([]), np.array([]), None, None

    thresholds = (f_sorted[cut] + f_sorted[cut + 1]) / 2

    ones_cumsum = np.cumsum(t_sorted)
    n_left = (cut + 1).astype(float)
    n_right = n - n_left
    ones_left = ones_cumsum[cut]
    ones_right = ones_cumsum[-1] - ones_left

    p1_left = ones_left / n_left
    p1_right = ones_right / n_right
    h_left = 1 - p1_left ** 2 - (1 - p1_left) ** 2
    h_right = 1 - p1_right ** 2 - (1 - p1_right) ** 2

    ginis = -(n_left / n) * h_left - (n_right / n) * h_right

    best = np.flatnonzero(ginis >= ginis.max() - 1e-12)[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    @staticmethod
    def _make_leaf(node, sub_y):
        node["type"] = "terminal"
        node["class"] = int(np.bincount(sub_y).argmax())

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = int(sub_y[0])
            return

        if (self.max_depth is not None and depth >= self.max_depth) or \
                (self.min_samples_split is not None and len(sub_y) < self.min_samples_split):
            self._make_leaf(node, sub_y)
            return
        min_leaf = self.min_samples_leaf if self.min_samples_leaf is not None else 1

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            column = sub_X[:, feature]

            if feature_type == "real":
                feature_vector = column.astype(float)
                cat_info = None
            elif feature_type == "categorical":
                categories, inverse, counts = np.unique(column, return_inverse=True, return_counts=True)
                inverse = inverse.ravel()
                clicks = np.bincount(inverse, weights=sub_y, minlength=len(categories))
                ratio = clicks / counts
                ranks = np.empty(len(categories), dtype=int)
                ranks[np.argsort(ratio, kind="stable")] = np.arange(len(categories))
                feature_vector = ranks[inverse].astype(float)
                cat_info = (categories, ranks)
            else:
                raise ValueError

            if feature_vector.min() == feature_vector.max():
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, min_samples_leaf=min_leaf)
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                else:
                    categories, ranks = cat_info
                    threshold_best = categories[ranks < threshold].tolist()

        if feature_best is None:
            self._make_leaf(node, sub_y)
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        not_split = np.logical_not(split)
        self._fit_node(sub_X[not_split], sub_y[not_split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = x[feature] < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) > 2:
            raise ValueError("Only binary classification is supported")
        y_encoded = np.searchsorted(self.classes_, y)
        self._tree = {}
        self._fit_node(X, y_encoded, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return self.classes_[np.array(predicted, dtype=int)]

    def get_depth(self):
        def depth(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))
        return depth(self._tree)

