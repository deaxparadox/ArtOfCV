import numpy as np

PAGE = {
    (0, 0): [0.9, 0.1, 0.0], (0, 1): [0.8, 0.2, 0.0],
    (1, 0): [0.2, 0.9, 0.1], (1, 1): [0.0, 0.1, 0.9],
}
QUERY = {"printer": [1.0, 0.0, 0.0], "jam": [0.0, 1.0, 0.0]}

positions = list(PAGE)
patches = np.array([PAGE[p] for p in positions])

if __name__ == "__main__":
    total = 0.0
    for word, vector in QUERY.items():
        similarity = patches @ np.array(vector)
        best = int(similarity.argmax())
        total += similarity[best]
        print(f"{word:8}-> patch {positions[best]}  {similarity[best]:.1f}")
    print(f"score {total:.1f}")
