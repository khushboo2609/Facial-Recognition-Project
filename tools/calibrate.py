"""Measure how well recognition works on YOUR people and cameras.

Put photos in a folder with one sub-folder per person:

    calibration_photos/
        Alex/   photo1.jpg photo2.jpg photo3.jpg ...
        Bala/   photo1.jpg photo2.jpg ...

Use at least 2 people and, for each, several photos taken the way the real
camera sees them (different days, light, distance). Then, from the backend
folder:

    python tools/calibrate.py calibration_photos

It compares every pair of photos:
  * same person  -> "genuine" similarity   (should be high)
  * different    -> "impostor" similarity  (should be low)
and prints, for several thresholds, how often a wrong person would be
accepted (false accept) and how often the right person would be rejected
(false reject), plus the threshold that keeps false accepts at or below 1%.
It also counts photos the quality check would skip. Nothing is saved or changed.
"""

import sys
import warnings
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services import recognition  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main(folder):
    root = Path(folder)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}")

    model = recognition.load_model()

    people = {}
    skipped = {"no_face": 0, "poor_quality": {}}
    total = 0

    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        vectors = []
        for path in sorted(person_dir.iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            total += 1
            image = cv2.imread(str(path))
            faces = model.get(image) if image is not None else []
            if not faces:
                skipped["no_face"] += 1
                continue
            face = recognition._largest_face(faces)
            problem = recognition.assess_quality(image, face)
            if problem:
                reason = problem["reason"]
                skipped["poor_quality"][reason] = skipped["poor_quality"].get(reason, 0) + 1
                continue  # the live camera would skip this photo too
            vectors.append(recognition._unit_embedding(face))
        if vectors:
            people[person_dir.name] = vectors

    usable = sum(len(v) for v in people.values())
    print(f"\nPhotos found: {total}   usable: {usable}   people: {len(people)}")
    print(f"No face found: {skipped['no_face']}")
    for reason, count in sorted(skipped["poor_quality"].items()):
        print(f"Skipped by quality check ({reason}): {count}")

    genuine, impostor = [], []
    for name, vectors in people.items():
        genuine += [float(a @ b) for a, b in combinations(vectors, 2)]
    for (_, va), (_, vb) in combinations(people.items(), 2):
        impostor += [float(a @ b) for a in va for b in vb]

    if not genuine or not impostor:
        raise SystemExit(
            "\nNeed at least 2 people and 2 usable photos of at least one person "
            "to measure anything. Add more photos and run again."
        )

    genuine, impostor = np.array(genuine), np.array(impostor)
    print(f"\nSame-person pairs: {len(genuine)}   mean {genuine.mean():.3f}   lowest {genuine.min():.3f}")
    print(f"Different-person pairs: {len(impostor)}   mean {impostor.mean():.3f}   highest {impostor.max():.3f}")

    print("\nthreshold   wrong person accepted   right person rejected")
    for t in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        far = float((impostor >= t).mean()) * 100
        frr = float((genuine < t).mean()) * 100
        print(f"  {t:.2f}      {far:6.2f}%                {frr:6.2f}%")

    candidates = np.arange(0.20, 0.90, 0.01)
    ok = [t for t in candidates if (impostor >= t).mean() <= 0.01]
    if ok:
        best = float(ok[0])
        print(f"\nLowest threshold with at most 1% wrong-person accepts: {best:.2f}"
              f"  (right person rejected at that setting: {float((genuine < best).mean()) * 100:.1f}%)")
    else:
        print("\nNo threshold keeps wrong-person accepts at or below 1%: the photos of "
              "different people are too similar. Check the photos and the camera.")

    print(f"\nCurrent settings: recognition 0.45, attendance 0.50, clear-winner margin {recognition.settings.MATCH_MARGIN}")
    print("With only a few photos these numbers are rough. The more real photos, the more reliable.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
