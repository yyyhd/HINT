import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch

from models.model_attention_mil_surv import MIL_Attention_fc_surv


MIN_SAMPLES = 1
MIN_CINDEX_SAMPLES = 3


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run survival inference and report C-index when enough cases are available."
    )
    parser.add_argument("--checkpoint_path", required=True, help="Path to model checkpoint.")
    parser.add_argument("--features_dir", required=True, help="Directory containing pt_files_* folders.")
    parser.add_argument("--csv_path", required=True, help="CSV with case IDs, survival time, and censorship.")
    parser.add_argument("--id_col", default="case_id", help="Patient/case ID column in csv_path.")
    parser.add_argument("--label_col", default="survival_months", help="Survival time column in csv_path.")
    parser.add_argument("--censorship_col", default="censorship", help="Censorship column in csv_path.")
    parser.add_argument(
        "--feature_scales",
        nargs="+",
        default=["pt_files_40", "pt_files_20"],
        help="Feature subfolders to concatenate, for example pt_files_40 pt_files_20.",
    )
    parser.add_argument("--n_classes", type=int, default=4, help="Number of survival bins.")
    parser.add_argument("--model_size", default="small", choices=["small", "big"])
    parser.add_argument("--drop_out", type=float, default=0.1)
    return parser.parse_args()


def clean_checkpoint(ckpt):
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    return {k.replace("module.", "").replace(".module", ""): v for k, v in ckpt.items()}


def load_model(args, device):
    model = MIL_Attention_fc_surv(
        n_classes=args.n_classes,
        size_arg=args.model_size,
        dropout=args.drop_out,
    )
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(clean_checkpoint(ckpt), strict=True)
    model = model.to(device)
    model.eval()
    return model


def find_case_feature_paths(features_dir, case_id, feature_scales):
    case_id = str(case_id).replace(".0", "")
    paths = []
    for scale in feature_scales:
        pattern = os.path.join(features_dir, scale, case_id, "*.pt")
        paths.extend(glob.glob(pattern))
    return sorted(paths)


def load_case_features(paths):
    features = []
    for path in paths:
        feature = torch.load(path, map_location="cpu")
        if feature.ndim != 2:
            raise ValueError("Feature tensor must be 2-D [num_patches, feature_dim]: {}".format(path))
        features.append(feature)

    feature_dims = {feature.shape[1] for feature in features}
    if len(feature_dims) != 1:
        raise ValueError("Feature dimensions do not match across scales: {}".format(sorted(feature_dims)))
    return torch.cat(features, dim=0)


def compute_c_index(event_times, censorships, risks):
    event_observed = (1 - np.asarray(censorships)).astype(bool)
    if event_observed.sum() == 0:
        raise ValueError("C-index cannot be computed because all selected cases are censored.")

    try:
        from sksurv.metrics import concordance_index_censored
        try:
            from sksurv.exceptions import NoComparablePairException
        except ImportError:
            NoComparablePairException = ValueError

        try:
            return concordance_index_censored(
                event_observed,
                np.asarray(event_times, dtype=float),
                np.asarray(risks, dtype=float),
                tied_tol=1e-08,
            )[0]
        except NoComparablePairException as exc:
            raise ValueError("C-index cannot be computed because there are no comparable pairs.") from exc
    except ImportError:
        from lifelines.utils import concordance_index

        c_index = concordance_index(
            np.asarray(event_times, dtype=float),
            -np.asarray(risks, dtype=float),
            event_observed=event_observed,
        )
        if np.isnan(c_index):
            raise ValueError("C-index cannot be computed because there are no comparable pairs.")
        return c_index


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.csv_path)
    required_cols = [args.id_col, args.label_col, args.censorship_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError("Missing required columns in csv_path: {}".format(missing_cols))

    df = df.drop_duplicates(args.id_col).reset_index(drop=True)

    model = load_model(args, device)

    rows = []
    missing_features = []
    for _, row in df.iterrows():
        case_id = row[args.id_col]
        feature_paths = find_case_feature_paths(args.features_dir, case_id, args.feature_scales)
        if not feature_paths:
            missing_features.append(str(case_id))
            continue

        patch_features = load_case_features(feature_paths).to(device)
        with torch.no_grad():
            _, survival, y_hat, _, _ = model(h=patch_features)
        risk = -torch.sum(survival, dim=1).item()

        rows.append(
            {
                "case_id": case_id,
                "event_time": float(row[args.label_col]),
                "censorship": int(row[args.censorship_col]),
                "risk": risk,
                "predicted_bin": int(y_hat.item()),
                "num_patches": int(patch_features.shape[0]),
                "feature_dim": int(patch_features.shape[1]),
            }
        )

    if len(rows) < MIN_SAMPLES:
        raise ValueError(
            "Need at least {} cases with features to run inference, but found {}. "
            "Cases without features include: {}".format(
                MIN_SAMPLES,
                len(rows),
                ", ".join(missing_features[:10]) if missing_features else "none",
            )
        )

    result_df = pd.DataFrame(rows)
    print(result_df.to_string(index=False))

    if len(result_df) >= MIN_CINDEX_SAMPLES:
        try:
            c_index = compute_c_index(
                result_df["event_time"].values,
                result_df["censorship"].values,
                result_df["risk"].values,
            )
            print("C-index: {:.4f}".format(c_index))
        except ValueError as exc:
            print("C-index: not computed; {}".format(exc))
    else:
        print(
            "C-index: not computed; need at least {} cases, found {}.".format(
                MIN_CINDEX_SAMPLES,
                len(result_df),
            )
        )


if __name__ == "__main__":
    main()
