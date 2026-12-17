from ch4_3_similarity_measures import dot


def best_image(query: tuple[float, ...], images: dict[str, tuple[float, ...]]) -> str:
    return max(images, key=lambda image_id: dot(query, images[image_id]))


def main() -> None:
    query = (1.0, 0.0)
    native_image_vectors = {
        "printer-panel": (0.0, 1.0),
        "carrier-schedule": (1.0, 0.0),
    }
    raw_winner = best_image(query, native_image_vectors)
    aligned_vectors = {name: (y, x) for name, (x, y) in native_image_vectors.items()}
    aligned_winner = best_image(query, aligned_vectors)

    assert raw_winner == "carrier-schedule"
    assert aligned_winner == "printer-panel"
    print("Equal dimensions, unaligned spaces:", raw_winner)
    print("After the illustrative alignment:", aligned_winner)


if __name__ == "__main__":
    main()
