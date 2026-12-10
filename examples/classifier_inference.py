"""Minimal CSV inference using an explicitly supplied, trusted checkpoint."""

import argparse

from fennomix_mhc.pipeline_api import predict_binding_classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_csv")
    parser.add_argument("checkpoint")
    parser.add_argument("output_csv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    predict_binding_classifier(
        args.dataset_csv, args.checkpoint, args.output_csv, device=args.device
    )


if __name__ == "__main__":
    main()
