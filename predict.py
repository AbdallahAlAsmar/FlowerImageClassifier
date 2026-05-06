import argparse
from pathlib import Path

from flower_utils import load_category_names, load_model, predict


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict flower class probabilities from an image.",
    )
    parser.add_argument("image_path", help="Path to input image.")
    parser.add_argument("saved_model", help="Path to saved Keras model")
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Return the top K most likely classes (default: 5).",
    )
    parser.add_argument(
        "--category_names",
        type=str,
        default=None,
        help="Path to JSON file mapping labels to flower names.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    image_path = Path(args.image_path)
    model_path = Path(args.saved_model)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if args.top_k <= 0:
        raise ValueError("--top_k must be a positive integer.")

    model = load_model(str(model_path))
    category_names = load_category_names(args.category_names)
    probabilities, classes = predict(str(image_path), model, top_k=args.top_k)

    print(f"Image: {image_path}")
    print(f"Model: {model_path}")
    print("")
    print("Top predictions:")
    for probability, class_id in zip(probabilities, classes):
        flower_name = category_names.get(class_id, class_id)
        print(f"{probability:.4f}\t{class_id}\t{flower_name}")


if __name__ == "__main__":
    main()
