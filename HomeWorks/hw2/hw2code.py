import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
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
    # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector)
    if feature_vector.ndim != 1 or target_vector.ndim != 1 or len(feature_vector) != len(target_vector):
        raise ValueError("feature_vector and target_vector must be one-dimensional and have equal length")
    if not np.all(np.isin(target_vector, [0, 1])):
        raise ValueError("target_vector must contain only 0 and 1")
    order = np.argsort(feature_vector, kind="stable")
    values = feature_vector[order]
    target = target_vector[order]
    positions = np.flatnonzero(values[1:] != values[:-1])
    if positions.size == 0:
        return np.array([]), np.array([]), None, None
    n_left = positions + 1
    n_right = len(target) - n_left
    positives_left = np.cumsum(target, dtype=float)[positions]
    positives_right = np.sum(target) - positives_left
    p_left = positives_left / n_left
    p_right = positives_right / n_right
    ginis = -(n_left * (2 * p_left * (1 - p_left)) +
              n_right * (2 * p_right * (1 - p_right))) / len(target)
    thresholds = values[positions] / 2.0 + values[positions + 1] / 2.0
    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf
    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]
        if (np.all(sub_y == sub_y[0]) or
                (self._max_depth is not None and depth >= self._max_depth) or
                len(sub_y) < (self._min_samples_split or 2)):
            return

        feature_best, threshold_best, gini_best, split_best = None, None, None, None
        min_leaf = self._min_samples_leaf or 1
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}
            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            else:
                categories, inverse, counts = np.unique(sub_X[:, feature], return_inverse=True, return_counts=True)
                positives = np.bincount(inverse, weights=sub_y, minlength=len(categories))
                ordered = categories[np.argsort(positives / counts, kind="stable")]
                categories_map = {category: rank for rank, category in enumerate(ordered)}
                feature_vector = np.array([categories_map[value] for value in sub_X[:, feature]])

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if not len(thresholds):
                continue
            sorted_values = np.sort(feature_vector)
            left_sizes = np.searchsorted(sorted_values, thresholds, side="left")
            valid = (left_sizes >= min_leaf) & (len(sub_y) - left_sizes >= min_leaf)
            if not np.any(valid):
                continue
            valid_indices = np.flatnonzero(valid)
            best_index = valid_indices[np.argmax(ginis[valid])]
            threshold, gini = thresholds[best_index], ginis[best_index]
            if gini_best is None or gini > gini_best:
                feature_best, gini_best = feature, gini
                split_best = feature_vector < threshold
                threshold_best = (threshold if feature_type == "real" else
                                  [key for key, rank in categories_map.items() if rank < threshold])

        if feature_best is None:
            return
        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self._feature_types[feature] == "real":
                go_left = x[feature] < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def get_depth(self) -> int:
        def depth(node) -> int:
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))

        return depth(self._tree)

    def fit(self, X, y):
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
