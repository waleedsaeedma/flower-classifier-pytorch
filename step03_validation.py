# STEP 3: Data Validation (guide section 3)
# bad image -> detect -> log -> skip -> continue

from PIL import Image

from step01_raw_data import load_paths_and_labels


def is_valid(path, min_side=64):
    try:
        with Image.open(path) as img:
            img.load()      # decodes every pixel: catches missing, empty, broken and cut-off files
            if min(img.size) < min_side:
                print(f"skipped {path.name}: too small {img.size}")
                return False
            return True
    except Exception as error:
        print(f"skipped {path.name}: {error}")
        return False


def validate(paths, labels):
    # keep each path together with its label, so they stay aligned
    pairs = [(p, l) for p, l in zip(paths, labels) if is_valid(p)]
    return [p for p, _ in pairs], [l for _, l in pairs]


if __name__ == "__main__":
    paths, labels = load_paths_and_labels()
    good_paths, good_labels = validate(paths, labels)
    print(f"good photos: {len(good_paths)} of {len(paths)}")
