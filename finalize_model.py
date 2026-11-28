"""Package the selected Step 2 SVM and verify inference in a fresh interpreter."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from fakejob.data import load_split, reference_features
from fakejob.evaluation import best_f1_threshold
from fakejob.features import STEP2_CONFIG, build_pipeline

ARTIFACT = Path("models/final_step2_model.joblib")
RESULTS = Path("results")
# These seven raw fields supply every input used by STEP2_CONFIG.
PROBES = pd.DataFrame([
    ["Support analyst", "Local software company", "Maintain customer accounts.",
     "Full-time", "Entry level", 0, 1],
    ["Administrative assistant", None, "Apply using below link for details.",
     "__unseen_employment_type__", None, 1, 0],
], columns=["title", "company_profile", "description", "employment_type",
            "required_experience", "telecommuting", "has_company_logo"])


def predict(bundle, postings):
    scores = bundle["model"].decision_function(reference_features(postings))
    probabilities = bundle["platt_calibrator"].predict_proba(scores.reshape(-1, 1))[:, 1]
    labels = (scores >= bundle["raw_threshold"]).astype(int)
    return pd.DataFrame({"score": scores, "fake_probability": probabilities, "label": labels})


def verify(path):
    bundle = joblib.load(path)
    predictions = predict(bundle, PROBES)
    expected = bundle["verification_predictions"]
    np.testing.assert_allclose(predictions[["score", "fake_probability"]],
                               expected[["score", "fake_probability"]], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(predictions.label, expected.label)
    np.testing.assert_array_equal(predictions.label, predictions.fake_probability >=
                                  bundle["calibrated_probability_threshold"])
    print(predictions.to_string(index=False))
    print("Reload verified for both postings, including a missing profile and an unseen category.")


def build():
    split = load_split()
    dev = split.model_df.loc[split.dev_index]
    assert dev.index.intersection(split.test_index).empty and len(dev) == 15001
    assert "__unseen_employment_type__" not in set(dev.employment_type.dropna())
    # Reuse verified grouped out-of-fold predictions. Each margin is relative
    # to that fold's threshold; add it back to recover the original SVM score.
    audit = pd.read_csv(RESULTS / "step2_development_predictions_repeat0.csv").set_index("job_id")
    folds = pd.read_csv(RESULTS / "step2_combined_folds.csv").query("repeat == 0").set_index("fold")
    assert audit.index.is_unique and set(audit.index) == set(dev.job_id)
    audit = audit.loc[dev.job_id]
    labels = dev.fraudulent.to_numpy()
    np.testing.assert_array_equal(audit.actual, labels)
    scores = (audit.margin_from_threshold + audit.fold.map(folds.threshold)).to_numpy()
    assert np.isfinite(scores).all()
    threshold = best_f1_threshold(labels, scores)
    platt = LogisticRegression(C=1e6).fit(scores.reshape(-1, 1), labels)
    probability_threshold = platt.predict_proba([[threshold]])[0, 1]
    # Fit once on all development postings after selecting the operating point.
    model = build_pipeline(STEP2_CONFIG).fit(reference_features(dev), labels)
    bundle = {"model": model, "platt_calibrator": platt, "raw_threshold": threshold,
              "calibrated_probability_threshold": probability_threshold,
              "sklearn_version": sklearn.__version__, "development_rows": len(dev)}
    bundle["verification_predictions"] = predict(bundle, PROBES)
    ARTIFACT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ARTIFACT.parent) as tmp:
        candidate = Path(tmp) / ARTIFACT.name
        joblib.dump(bundle, candidate, compress=3)
        subprocess.run([sys.executable, __file__, "--verify", str(candidate)], check=True)
        candidate.replace(ARTIFACT)
    print(f"Saved {ARTIFACT}; raw threshold {threshold:.8f}, probability threshold {probability_threshold:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs="?", const=str(ARTIFACT))
    args = parser.parse_args()
    if sklearn.__version__ != "1.6.1":
        parser.error("Use the project's scikit-learn 1.6.1 environment.")
    if args.verify:
        verify(args.verify)
    else:
        build()
