import sys
from src.preprocessor import load_and_skeletonize
from src.analyzer import extract_simplified_curves
from src.scorer import render_scoring_guide


def build_scoring_template(
    input_path: str,
    output_path: str,
    loaf_type: str = "batard",
) -> None:
    skeleton = load_and_skeletonize(input_path)
    curves = extract_simplified_curves(skeleton)
    render_scoring_guide(curves, skeleton.shape, output_path, loaf_type=loaf_type)
    print(f"Scoring guide generated ({len(curves)} cuts, {loaf_type}) -> {output_path}")


if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "samples/wheat_ear.png"
    selected_loaf = sys.argv[2] if len(sys.argv) > 2 else "batard"
    build_scoring_template(
        input_file,
        "output/scoring_guide.png",
        loaf_type=selected_loaf,
    )