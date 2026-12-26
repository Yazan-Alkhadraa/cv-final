
"""Evaluate ArabicTemplateLetterReader on generated Arabic character samples.

Run from the project root:
    python -m src.reading.evaluate_ar_reader
"""

import csv
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from .arabic_reader import ArabicTemplateLetterReader, render_letter
from .arabic_alphabet import LETTERS, NONE


TEST_LETTERS = tuple(LETTERS.keys())
TEST_RATIOS = (0.55, 0.62, 0.72)
TEST_BLURS = (0.0, 1.0)


def diagnose(reader, image):
    """Collect recognition details without changing the reader."""

    binary = reader._binarize(image)

    if binary is None:
        return {
            "body_group": "<empty>",
            "body_score": 0.0,
            "dot_components": 0,
            "estimated_dot_count": 0,
            "dot_position": NONE,
        }

    split = reader._split_body_dots(binary)

    if split is None:
        return {
            "body_group": "<empty>",
            "body_score": 0.0,
            "dot_components": 0,
            "estimated_dot_count": 0,
            "dot_position": NONE,
        }

    body, dots = split

    # Best body-template match
    vector = reader._to_vector(reader._normalize_character(body))
    scores = reader._bank @ vector

    group_scores = {
        group: float(np.max(scores[indices]))
        for group, indices in reader._group_indices.items()
    }

    best_group = max(group_scores, key=group_scores.get)
    best_body_score = (group_scores[best_group] + 1.0) / 2.0

    # Number of connected components classified as dots
    dot_components = max(
        0,
        cv.connectedComponentsWithStats(
            dots.astype(np.uint8), connectivity=8
        )[0] - 1
    )

    # _dot_probabilities returns (probabilities, position)
    dot_result = reader._dot_probabilities(body, dots)
    probabilities, position = dot_result

    estimated_count = int(np.argmax(probabilities))

    return {
        "body_group": best_group,
        "body_score": best_body_score,
        "dot_components": dot_components,
        "estimated_dot_count": estimated_count,
        "dot_position": position,
    }


def evaluate(reader):
    confusion = Counter()
    totals = Counter()
    correct = Counter()
    errors = []
    diagnostics = []

    for true_letter in TEST_LETTERS:
        for font in reader.fonts:
            for ratio in TEST_RATIOS:
                for sigma in TEST_BLURS:
                    image = render_letter(
                        true_letter, font, font_ratio=ratio
                    )

                    if sigma:
                        image = cv.GaussianBlur(
                            image, (0, 0), sigma
                        )

                    result = reader.classify_cell(image)
                    predicted = result.letter or "<empty>"

                    diagnostic = diagnose(reader, image)

                    totals[true_letter] += 1
                    confusion[(true_letter, predicted)] += 1

                    row = {
                        "true_letter": true_letter,
                        "predicted_letter": predicted,
                        "font": Path(font).name,
                        "font_ratio": ratio,
                        "blur_sigma": sigma,
                        "body_group": diagnostic["body_group"],
                        "body_score": f'{diagnostic["body_score"]:.4f}',
                        "dot_components": diagnostic["dot_components"],
                        "estimated_dot_count": diagnostic["estimated_dot_count"],
                        "dot_position": diagnostic["dot_position"],
                        "confidence": f"{result.confidence:.4f}",
                    }

                    diagnostics.append(row)

                    if predicted == true_letter:
                        correct[true_letter] += 1
                    else:
                        errors.append(row)

    return confusion, totals, correct, errors, diagnostics


def write_confusion(path, confusion):
    labels = list(TEST_LETTERS) + ["<empty>"]

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\predicted", *labels])

        for true_letter in TEST_LETTERS:
            writer.writerow([
                true_letter
            ] + [
                confusion[(true_letter, predicted)]
                for predicted in labels
            ])


def write_per_letter(path, totals, correct):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "letter", "samples", "correct", "accuracy_percent"
        ])

        for letter in TEST_LETTERS:
            total = totals[letter]
            good = correct[letter]
            accuracy = 100.0 * good / total if total else 0.0

            writer.writerow([
                letter, total, good, f"{accuracy:.2f}"
            ])


def write_diagnostics(path, rows):
    fields = [
        "true_letter",
        "predicted_letter",
        "font",
        "font_ratio",
        "blur_sigma",
        "body_group",
        "body_score",
        "dot_components",
        "estimated_dot_count",
        "dot_position",
        "confidence",
    ]

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    reader = ArabicTemplateLetterReader(debug=False)

    confusion, totals, correct, errors, diagnostics = evaluate(reader)

    output_dir = Path.cwd()

    write_confusion(
        output_dir / "ar_eval_confusion.csv", confusion
    )
    write_per_letter(
        output_dir / "ar_eval_per_letter.csv", totals, correct
    )
    write_diagnostics(
        output_dir / "ar_eval_diagnostics.csv", diagnostics
    )
    write_diagnostics(
        output_dir / "ar_eval_errors.csv", errors
    )

    sample_count = sum(totals.values())
    correct_count = sum(correct.values())
    accuracy = (
        100.0 * correct_count / sample_count
        if sample_count else 0.0
    )

    print(f"Fonts: {len(reader.fonts)}")
    print(f"Letters: {len(TEST_LETTERS)}")
    print(f"Samples: {sample_count}")
    print(f"Correct: {correct_count}")
    print(f"Overall accuracy: {accuracy:.2f}%")

    print("\nMost frequent confusions:")
    ranked = [
        (count, true_letter, predicted)
        for (true_letter, predicted), count in confusion.items()
        if true_letter != predicted
    ]

    for count, true_letter, predicted in sorted(
        ranked, reverse=True
    )[:20]:
        print(f"  {true_letter} -> {predicted}: {count}")

    print("\nPer-letter accuracy:")
    for letter in TEST_LETTERS:
        total = totals[letter]
        rate = (
            100.0 * correct[letter] / total
            if total else 0.0
        )
        print(f"  {letter}: {correct[letter]}/{total} ({rate:.1f}%)")

    print(
        "\nSaved: ar_eval_confusion.csv, "
        "ar_eval_per_letter.csv, ar_eval_errors.csv, "
        "ar_eval_diagnostics.csv"
    )


if __name__ == "__main__":
    main()
