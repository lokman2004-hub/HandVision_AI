from collections import Counter, deque


class TemporalSmoothing:
    def __init__(self, window=5):
        self.labels = deque(maxlen=window)

    def update(self, label):
        if label in {"Aucune main", "Landmarks invalides", "Geste incertain"}:
            self.labels.clear()
            return label
        self.labels.append(label)
        counts = Counter(self.labels)
        return max(reversed(self.labels), key=counts.get)
