import numpy as np


def brute_force(vectors, colors, query, color, limit):
    """Return the best (id, score) pairs. A color of None searches every color."""
    results = []
    for i in range(len(vectors)):
        if colors[i] is None:  # deleted
            continue
        if color is not None and colors[i] != color:
            continue
        score = float(np.dot(vectors[i], query))
        results.append((i, score))
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results[:limit]


if __name__ == "__main__":
    vectors = np.array([[1, 0], [0, 1], [2, 2], [5, 5]], dtype=np.float32)
    colors = ["red", "red", "red", "blue"]
    query = np.array([1, 2], dtype=np.float32)
    print(brute_force(vectors, colors, query, "red", 2))
