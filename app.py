"""Streamlit demo of the final fake job posting model.

Run from the repository root:  streamlit run app.py

The demo only loads the saved final model (models/final_step2_model.joblib) and the saved
development out-of-fold predictions. It does not download the dataset and never touches the
test split.
"""
import html
from pathlib import Path
import re

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from fakejob.data import reference_features
from finalize_model import ARTIFACT, predict

RESULTS = Path("results")
EMPLOYMENT_TYPES = ["Full-time", "Part-time", "Contract", "Temporary", "Other", "Unknown"]
EXPERIENCE_LEVELS = ["Entry level", "Associate", "Mid-Senior level", "Director", "Executive",
                     "Internship", "Not Applicable", "Unknown"]
TOKEN = re.compile(r"(?u)\b\w\w+\b")  # same token pattern as the word TF-IDF
FAKE_RGB, REAL_RGB = "190, 75, 40", "40, 95, 150"
MIN_COVERAGE = 0.6  # below this share of known words the demo does not show a verdict

# Hand-written examples (not taken from the dataset) that show typical patterns.
EXAMPLES = {
    "Software engineer": {
        "title": "Backend Software Engineer",
        "company_profile": "We are a 60-person software company in Austin building scheduling "
                           "tools for clinics. Our team values code review, testing and "
                           "sustainable working hours.",
        "description": "You will design and maintain REST APIs in Python, work with PostgreSQL, "
                       "review pull requests and take part in an on-call rotation. You will "
                       "collaborate with product managers and designers on new features.",
        "employment_type": "Full-time", "required_experience": "Mid-Senior level",
        "telecommuting": False, "has_company_logo": True,
    },
    "Data entry from home": {
        "title": "Data Entry Clerk - Work From Home",
        "company_profile": "",
        "description": "Earn $500 weekly working from home! No experience needed. Simple data "
                       "entry and typing tasks, flexible hours. Apply using below link and send "
                       "your details to our hiring manager today. Limited positions available, "
                       "urgent hiring.",
        "employment_type": "Part-time", "required_experience": "Unknown",
        "telecommuting": True, "has_company_logo": False,
    },
    "Office assistant": {
        "title": "Administrative Assistant",
        "company_profile": "",
        "description": "Our office is looking for an administrative assistant to answer phones, "
                       "schedule meetings and prepare documents. Good communication skills and "
                       "experience with Microsoft Office are required.",
        "employment_type": "Full-time", "required_experience": "Entry level",
        "telecommuting": False, "has_company_logo": False,
    },
}

CSS = """
<style>
#MainMenu, footer, [data-testid="stDecoration"] {visibility: hidden;}
.block-container {padding-top: 2.6rem; max-width: 1120px;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family: Georgia, 'Times New Roman', serif !important;
  font-weight: 600 !important; letter-spacing: -0.01em;}
.stApp h1 {font-size: 3rem !important; line-height: 1.1 !important;}
.lede {color: #4a4943; font-size: 1.1rem; max-width: 40rem; margin: 0.2rem 0 1.8rem;}
.verdict {background: var(--tint); padding: 1.4rem 1.5rem 1.2rem; border-radius: 6px;}
.verdict .label {font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase;
                 color: var(--accent); font-weight: 700;}
.verdict .headline {font-family: Georgia, serif; font-size: 2.4rem; line-height: 1.1;
                    color: var(--accent); margin: 0.2rem 0 0.5rem;}
.verdict .sub {font-size: 1rem; color: #1d1d1b;}
.verdict .note {font-size: 0.92rem; color: #4a4943; margin: 0.8rem 0 0;}
.scale {position: relative; height: 10px; background: rgba(0,0,0,0.08); border-radius: 5px;
        margin: 0.9rem 0 0.3rem;}
.scale .fill {position: absolute; left: 0; top: 0; bottom: 0; background: var(--accent); border-radius: 5px;}
.scale .tick {position: absolute; top: -5px; bottom: -5px; width: 2px; background: #1d1d1b;}
.scale-labels {display: flex; justify-content: space-between; font-size: 0.75rem; color: #6b6a63;}
.reasons {list-style: none; padding: 0; margin: 0.2rem 0 0.6rem;}
.reasons li {padding: 0.5rem 0 0.5rem 1.2rem; border-bottom: 1px solid #ece8de; position: relative;
             font-size: 0.97rem;}
.reasons li::before {content: ""; position: absolute; left: 0; top: 0.95rem; width: 8px; height: 8px;
                     border-radius: 50%; background: var(--dot);}
.small {font-size: 0.8rem; color: #8a887f; margin-top: 0.4rem;}
.placeholder {color: #8a887f; border: 1px dashed #cfc9bb; border-radius: 6px; padding: 3rem 1.2rem;
              text-align: center;}
.marked {line-height: 1.9; font-size: 0.95rem; background: #fff; border: 1px solid #ddd8cc;
         padding: 0.8rem 1rem; max-height: 320px; overflow-y: auto; border-radius: 4px;}
.marked .field {display: block; font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase;
                color: #8a887f; margin-top: 0.5rem;}
.marked mark {padding: 0.05rem 0.15rem; border-radius: 2px; color: inherit;}
.legend {font-size: 0.8rem; color: #6b6a63; margin: 0 0 0.3rem;}
.legend span {padding: 0 0.3rem; border-radius: 2px;}
.parts {font-size: 0.88rem; width: 100%; border-collapse: collapse; margin-top: 0.6rem;}
.parts td {padding: 0.3rem 0; border-bottom: 1px solid #ece8de;}
.parts td.num {text-align: right; font-variant-numeric: tabular-nums;}
.big3 {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 0.6rem 0 1.4rem;}
.big3 div {border-top: 3px solid var(--line); padding-top: 0.6rem;}
.big3 b {display: block; font-family: Georgia, serif; font-size: 2.3rem; font-weight: 500; line-height: 1.1;}
.big3 span {font-size: 0.95rem; color: #4a4943;}
@media (max-width: 760px) {.big3 {grid-template-columns: 1fr;} .stApp h1 {font-size: 2.2rem !important;}}
</style>
"""


@st.cache_resource
def load_bundle():
    return joblib.load(ARTIFACT)


@st.cache_data
def development_scores():
    """Raw SVM scores of every development posting from its out-of-fold model (repeat 0).

    finalize_model.py used the same scores to choose the threshold and fit the Platt
    calibrator, so the curve shows exactly how the operating point was chosen.
    """
    audit = pd.read_csv(RESULTS / "step2_development_predictions_repeat0.csv")
    folds = pd.read_csv(RESULTS / "step2_combined_folds.csv").query("repeat == 0").set_index("fold")
    scores = (audit.margin_from_threshold + audit.fold.map(folds.threshold)).to_numpy()
    return scores, audit.actual.to_numpy()


@st.cache_data
def threshold_curve(_platt, scores, labels):
    """Precision, recall and F1 of the fake class on a grid of probability thresholds."""
    probabilities = _platt.predict_proba(scores.reshape(-1, 1))[:, 1]
    rows = []
    for threshold in np.round(np.arange(0.02, 0.99, 0.01), 2):
        flagged = probabilities >= threshold
        tp = int((flagged & (labels == 1)).sum())
        fp = int((flagged & (labels == 0)).sum())
        fn = int((~flagged & (labels == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
                     "detected": tp, "missed": fn, "false_alarms": fp})
    return pd.DataFrame(rows)


@st.cache_data
def model_comparison():
    """Paired change in F1 of each later candidate against the final SVM on the same folds."""
    keys = ["repeat", "fold"]
    final = pd.read_csv(RESULTS / "step2_combined_folds.csv").set_index(keys).f1
    candidates = {
        "Text cleaning": "text_cleaning_folds.csv",
        "LightGBM stacking": "step3_stacking_folds.csv",
        "Interaction feature (empty profile)": "f1_B_interaction_folds.csv",
        "SVM + logistic regression": "f1_C_ensemble_folds.csv",
        "Sentence embeddings": "step3_embeddings_folds.csv",
    }
    rows = []
    for name, file in candidates.items():
        diff = pd.read_csv(RESULTS / file).set_index(keys).f1.sub(final).dropna()
        rows.append((name, diff.mean(), f"{(diff > 0).sum()}/{len(diff)}"))
    groups = pd.read_csv(RESULTS / "f1_overview.csv").set_index("variant").loc["A_group_thresholds"]
    rows.append(("Separate thresholds (empty profile)", groups["Δ F1"], groups["F1 wins"]))
    step5 = pd.read_csv(RESULTS / "step5_distilbert_folds.csv").pivot_table(
        index="fold", columns="model", values="f1")
    for name, model in [("SVM + DistilBERT", "ensemble"), ("DistilBERT alone", "bert")]:
        diff = step5[model] - step5["svm"]
        rows.append((name, diff.mean(), f"{(diff > 0).sum()}/{len(diff)}"))
    table = pd.DataFrame(rows, columns=["candidate", "delta_f1", "wins"])
    table["candidate"] = table.candidate + "  ·  won " + table.wins
    return table.sort_values("delta_f1", ascending=False)


def explain(bundle, posting):
    """Split the SVM score into contributions (coefficient x feature value).

    Returns the contribution of each feature block and of each word or two-word phrase.
    """
    transformer, svm = bundle["model"][0], bundle["model"][-1]
    row = transformer.transform(reference_features(posting)).tocsr()
    weights = svm.coef_.ravel()
    blocks = {block: float((row[:, part] @ weights[part])[0])
              for block, part in transformer.output_indices_.items() if part.stop > part.start}
    word = transformer.output_indices_["word"]
    words = row[:, word]
    names = transformer.get_feature_names_out()[word]
    terms = dict(zip(names[words.indices], words.data * weights[word][words.indices]))
    terms = {name.removeprefix("word__"): value for name, value in terms.items()}
    return blocks, float(svm.intercept_[0]), terms


def word_coverage(bundle, text):
    """Share of the posting's words that the word TF-IDF saw during training."""
    vocabulary = bundle["model"][0].named_transformers_["word"].vocabulary_
    tokens = TOKEN.findall(text.lower())
    return sum(token in vocabulary for token in tokens) / len(tokens) if tokens else 0.0


def reasons(bundle, blocks, terms, posting):
    """Plain-language reasons for the score, strongest first."""
    row = posting.iloc[0]
    transformer, svm = bundle["model"][0], bundle["model"][-1]
    names = list(transformer.get_feature_names_out())
    weight = dict(zip(names, svm.coef_.ravel()))
    found = []

    def quote(items):
        return ", ".join(f"“{term}”" for term, _ in items)

    fake_terms = sorted(((t, v) for t, v in terms.items() if v > 0.03), key=lambda x: -x[1])[:4]
    real_terms = sorted(((t, v) for t, v in terms.items() if v < -0.03), key=lambda x: x[1])[:4]
    if fake_terms:
        found.append((sum(v for _, v in fake_terms), "fake",
                      f"Uses wording that is common in fake postings: {quote(fake_terms)}."))
    if real_terms:
        found.append((sum(v for _, v in real_terms), "real",
                      f"Uses wording that is common in real postings: {quote(real_terms)}."))
    if abs(blocks["char"]) >= 0.2:
        side = "fake" if blocks["char"] > 0 else "real"
        found.append((blocks["char"], side, f"The spelling and word fragments overall resemble {side} postings."))
    logo = weight["binary__has_company_logo"]
    if row.has_company_logo:
        found.append((logo, "real", "Shows a company logo, which counts towards a real posting."))
    else:
        found.append((abs(logo) / 2, "fake", "Has no company logo; postings with a logo get a push "
                                             "towards real, this one does not."))
    if not row.company_profile:
        found.append((0.2, "fake", "Has no company profile, so the model has less text to judge. "
                                   "Two thirds of the fake postings in the data have none, against "
                                   "one in six real postings."))
    if row.telecommuting:
        found.append((weight["binary__telecommuting"], "fake",
                      "Is a remote position, which is slightly more common among fake postings."))
    if abs(blocks["categorical"]) >= 0.1:
        side = "fake" if blocks["categorical"] > 0 else "real"
        found.append((blocks["categorical"], side, f"The employment type and experience level "
                                                   f"({row.employment_type}, {row.required_experience}) "
                                                   f"lean towards {side}."))
    return sorted(found, key=lambda item: -abs(item[0]))


def marked_text(text, terms, scale):
    """Highlight each token by its word and phrase contributions (phrases split between both words)."""
    spans = list(TOKEN.finditer(text))
    tokens = [m.group().lower() for m in spans]
    out, last = [], 0
    for i, match in enumerate(spans):
        value = terms.get(tokens[i], 0.0)
        if i > 0:
            value += terms.get(f"{tokens[i - 1]} {tokens[i]}", 0.0) / 2
        if i + 1 < len(tokens):
            value += terms.get(f"{tokens[i]} {tokens[i + 1]}", 0.0) / 2
        out.append(html.escape(text[last:match.start()]))
        word = html.escape(match.group())
        strength = min(abs(value) / scale, 1.0) if scale else 0.0
        if strength >= 0.08:
            rgb = FAKE_RGB if value > 0 else REAL_RGB
            out.append(f'<mark style="background: rgba({rgb}, {0.12 + 0.5 * strength:.2f})" '
                       f'title="{value:+.3f}">{word}</mark>')
        else:
            out.append(word)
        last = match.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def percent(probability):
    return ">99.9%" if probability > 0.999 else "<0.1%" if probability < 0.001 else f"{probability:.1%}"


@st.cache_data
def similar_postings(_platt, scores, labels, probability):
    """How often development postings with a similar estimate were actually fake."""
    edges = [0.0, 0.05, 0.2, 0.46, 0.8, 0.95, 1.0001]
    estimates = _platt.predict_proba(scores.reshape(-1, 1))[:, 1]
    band = np.searchsorted(edges, probability, side="right") - 1
    inside = (estimates >= edges[band]) & (estimates < edges[band + 1])
    return edges[band], min(edges[band + 1], 1.0), int(inside.sum()), float(labels[inside].mean())


@st.cache_data
def cross_validation_summary():
    """Fair (nested) estimates over the 15 grouped CV folds of the final configuration."""
    folds = pd.read_csv(RESULTS / "step2_combined_folds.csv")
    caught = folds.recall * folds.n_fake
    false_alarms = caught / folds.precision - caught
    return (folds.recall.mean(), folds.precision.mean(),
            (false_alarms / (folds.n_test - folds.n_fake)).mean())


def verdict_card(probability, flagged, threshold, similar):
    accent = f"rgb({FAKE_RGB})" if flagged else f"rgb({REAL_RGB})"
    tint = f"rgba({FAKE_RGB}, 0.10)" if flagged else f"rgba({REAL_RGB}, 0.09)"
    low, high, count, fake_share = similar
    rate = (f"{fake_share * 100:.0f} in 100" if fake_share >= 0.01
            else f"{fake_share * 1000:.0f} in 1,000")
    return f"""
<div class="verdict" style="--accent: {accent}; --tint: {tint}">
  <div class="label">Result</div>
  <div class="headline">{"Looks fake" if flagged else "Looks real"}</div>
  <div class="sub">Estimated chance that it is a fake posting: <b>{percent(probability)}</b></div>
  <div class="scale">
    <div class="fill" style="width: {max(probability * 100, 1):.1f}%"></div>
    <div class="tick" style="left: {threshold * 100:.1f}%"></div>
  </div>
  <div class="scale-labels"><span>0%</span><span>marked fake from {threshold:.0%}</span><span>100%</span></div>
  <p class="note">In our data, {rate} postings with a similar estimate ({low:.0%}–{high:.0%},
  {count:,} postings) were actually fake.</p>
</div>"""


def unknown_card(coverage, probability):
    return f"""
<div class="verdict" style="--accent: #6b6a63; --tint: rgba(0, 0, 0, 0.05)">
  <div class="label">Result</div>
  <div class="headline">Cannot tell</div>
  <div class="sub">The model recognises only <b>{coverage:.0%}</b> of the words in this posting.</div>
  <p class="note">It learned from English job postings, so its estimate here ({percent(probability)})
  would come from the checkboxes, not from the text. Try an English posting.</p>
</div>"""


st.set_page_config(page_title="Fake job posting check", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
bundle = load_bundle()
threshold_probability = float(bundle["calibrated_probability_threshold"])

st.title("Is this job posting fake?")
st.markdown('<p class="lede">Paste a job posting. The model estimates how likely it is to be '
            'fake and shows what that estimate is based on.</p>', unsafe_allow_html=True)

left, right = st.columns([1.05, 1], gap="large")
with left:
    choice = st.pills("Try an example", list(EXAMPLES), key="example")
    example = EXAMPLES.get(choice, {})
    with st.form("posting", border=False):
        title = st.text_input("Job title", example.get("title", ""))
        profile = st.text_area("About the company", example.get("company_profile", ""), height=80,
                               placeholder="Leave empty if the posting says nothing about the company")
        description = st.text_area("Job description", example.get("description", ""), height=180)
        has_logo = st.checkbox("The posting shows a company logo", example.get("has_company_logo", False))
        with st.expander("More details (optional)"):
            col_a, col_b = st.columns(2)
            employment = col_a.selectbox("Employment type", EMPLOYMENT_TYPES,
                                         EMPLOYMENT_TYPES.index(example.get("employment_type", "Unknown")))
            experience = col_b.selectbox("Required experience", EXPERIENCE_LEVELS,
                                         EXPERIENCE_LEVELS.index(example.get("required_experience", "Unknown")))
            telecommuting = st.checkbox("Remote position", example.get("telecommuting", False))
        submitted = st.form_submit_button("Check this posting", type="primary", width="stretch")

with right:
    if submitted and not description.strip():
        st.warning("Please enter a job description.")
    elif submitted:
        posting = pd.DataFrame([{
            "title": title, "company_profile": profile.strip() or None, "description": description,
            "employment_type": employment, "required_experience": experience,
            "telecommuting": int(telecommuting), "has_company_logo": int(has_logo),
        }])
        result = predict(bundle, posting).iloc[0]
        probability = float(result.fake_probability)
        coverage = word_coverage(bundle, " ".join([title, profile, description]))
        blocks, intercept, terms = explain(bundle, posting)

        if coverage < MIN_COVERAGE:
            st.markdown(unknown_card(coverage, probability), unsafe_allow_html=True)
        else:
            similar = similar_postings(bundle["platt_calibrator"], *development_scores(), probability)
            st.markdown(verdict_card(probability, bool(result.label), threshold_probability, similar),
                        unsafe_allow_html=True)
            st.markdown("#### Why")
            items = "".join(
                f'<li style="--dot: rgb({FAKE_RGB if side == "fake" else REAL_RGB})">{text}</li>'
                for _, side, text in reasons(bundle, blocks, terms, posting)[:3])
            st.markdown(f'<ul class="reasons">{items}</ul>', unsafe_allow_html=True)
            st.markdown('<div class="small">An estimate from the wording and a few fields. It cannot '
                        'check whether the company or the job really exists.</div>',
                        unsafe_allow_html=True)

            with st.expander("Show the posting with highlighted words"):
                scale = max((abs(v) for v in terms.values()), default=0.0)
                fields = [("Title", title), ("About the company", profile.strip() or "(empty)"),
                          ("Description", description)]
                body = "".join(f'<span class="field">{name}</span>{marked_text(text, terms, scale)}'
                               for name, text in fields)
                st.markdown(
                    f'<div class="legend"><span style="background: rgba({FAKE_RGB}, .35)">towards fake'
                    f'</span> <span style="background: rgba({REAL_RGB}, .35)">towards real</span> · '
                    f'darker means a stronger effect</div><div class="marked">{body}</div>',
                    unsafe_allow_html=True)
                parts = [("Words and two-word phrases", blocks["word"]),
                         ("Character patterns (3–5 letters)", blocks["char"]),
                         ("Employment type and experience", blocks["categorical"]),
                         ("Logo and remote flags", blocks["binary"]),
                         ("Constant", intercept)]
                rows = "".join(f'<tr><td>{name}</td><td class="num">{value:+.3f}</td></tr>'
                               for name, value in parts)
                st.markdown(
                    f'<table class="parts">{rows}<tr><td><b>SVM score</b> (marked fake from '
                    f'{bundle["raw_threshold"]:.3f})</td><td class="num"><b>{result.score:+.3f}</b>'
                    f'</td></tr></table>', unsafe_allow_html=True)
                st.caption(f"The model recognises {coverage:.0%} of the words in this posting.")
    else:
        st.markdown('<div class="placeholder">Pick an example or paste a posting,<br>then press '
                    '<b>Check this posting</b>.</div>', unsafe_allow_html=True)

st.write("")
st.divider()
st.markdown("### How reliable is it?")
recall, precision, false_alarm_rate = cross_validation_summary()
st.markdown(
    f'<div class="big3">'
    f'<div style="--line: rgb({FAKE_RGB})"><b>{recall * 100:.0f} of 100</b>'
    f'<span>fake postings are caught</span></div>'
    f'<div style="--line: rgb({REAL_RGB})"><b>{precision * 100:.0f} of 100</b>'
    f'<span>postings it marks as fake really are fake</span></div>'
    f'<div style="--line: #8a887f"><b>{false_alarm_rate * 1000:.0f} of 1,000</b>'
    f'<span>real postings are wrongly marked as fake</span></div>'
    f'</div>', unsafe_allow_html=True)
st.caption("Measured on 15,001 postings with grouped cross-validation: each posting was judged by a "
           "model that had not seen it or any near-copy of it.")

with st.expander("Catch more fakes or raise fewer false alarms? Move the threshold"):
    curve = threshold_curve(bundle["platt_calibrator"], *development_scores())
    threshold = st.slider("Mark a posting as fake from this estimate on", 0.02, 0.98,
                          round(threshold_probability, 2), 0.01, format="%.2f")
    point = curve.loc[(curve.threshold - threshold).abs().idxmin()]
    st.markdown(f"At **{threshold:.0%}** the model catches **{point.recall * 100:.0f} of 100** fake "
                f"postings, and **{point.precision * 100:.0f} of 100** postings it marks are really "
                f"fake. The final model uses {threshold_probability:.0%}.")
    long = curve.melt("threshold", ["recall", "precision"], var_name="metric")
    long["metric"] = long.metric.map({"recall": "fake postings caught",
                                      "precision": "marked postings that are fake"})
    lines = alt.Chart(long).mark_line(strokeWidth=2.5).encode(
        x=alt.X("threshold:Q", title="Threshold", axis=alt.Axis(format="%")),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("metric:N", title=None,
                        scale=alt.Scale(range=[f"rgb({FAKE_RGB})", f"rgb({REAL_RGB})"]),
                        legend=alt.Legend(orient="bottom", labelLimit=300)),
    )
    current = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(color="#1d1d1b").encode(x="x:Q")
    st.altair_chart((lines + current).properties(height=260), width="stretch")
    st.caption("Uses the same development predictions that chose the threshold, so the numbers "
               "here are slightly optimistic.")

with st.expander("Why this model? It was compared with 8 alternatives"):
    comparison = model_comparison()
    st.markdown("Each bar shows how much better (right) or worse (left) an alternative did than the "
                "final model, on exactly the same data splits. None was clearly better, including a "
                "fine-tuned DistilBERT transformer.")
    bars = alt.Chart(comparison).mark_bar(height=16).encode(
        x=alt.X("delta_f1:Q", title="Change in F1 against the final model", axis=alt.Axis(format="+.2f")),
        y=alt.Y("candidate:N", sort=None, title=None, axis=alt.Axis(labelLimit=280)),
        color=alt.condition("datum.delta_f1 > 0", alt.value(f"rgb({REAL_RGB})"), alt.value("#b8b2a3")),
        tooltip=["candidate", alt.Tooltip("delta_f1:Q", format="+.4f", title="Δ F1")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#1d1d1b").encode(x="x:Q")
    st.altair_chart((bars + zero).properties(height=34 * len(comparison)), width="stretch")
    st.caption("A change was adopted only if it won in at least 12 of 15 splits (5 of 5 for "
               "DistilBERT, which was tested on five).")

with st.expander("About the model and the data"):
    st.markdown("""
**Data.** EMSCAD: 17,880 job postings from 2012–2014, about 5% of them fake. After removing exact
duplicates and postings without a description, 17,598 remain (855 fake).

**Model.** Word and character TF-IDF features of the title, company text and description, plus
employment type, experience level and the logo and remote flags, fed to a class-weighted linear
SVM. Platt scaling turns its score into a probability.

| | Fake postings caught | Marked postings that are fake | F1 |
|---|---|---|---|
| Cross-validation (15,001 postings) | 75% | 83% | 0.789 |
| Held-out test split (2,597 postings) | 83% | 91% | 0.869 |

The test split was also looked at earlier in the project, so the cross-validation figures are the
more conservative ones.

**Limits.** The model only reads English. It can miss fake postings written in ordinary language
without a company profile, and it can wrongly flag real postings that have no profile or logo
(try the *Office assistant* example).
""")

with st.expander("Check many postings at once (CSV file)"):
    st.markdown("Columns: `title`, `company_profile`, `description`, `employment_type`, "
                "`required_experience`, `telecommuting`, `has_company_logo` (0/1). Only "
                "`description` is required.")
    upload = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
    if upload is not None:
        batch = pd.read_csv(upload)
        if "description" not in batch:
            st.error("The file needs at least a `description` column.")
        else:
            for column in ["title", "company_profile", "employment_type", "required_experience"]:
                batch[column] = batch[column] if column in batch else None
            for column in ["telecommuting", "has_company_logo"]:
                batch[column] = batch[column].fillna(0).astype(int) if column in batch else 0
            scored = predict(bundle, batch).set_index(batch.index)
            out = batch.assign(fake_probability=scored.fake_probability.round(4),
                               marked_fake=scored.label.astype(bool))
            st.markdown(f"**{int(scored.label.sum())} of {len(out)}** postings marked as fake.")
            st.dataframe(out.sort_values("fake_probability", ascending=False)[
                ["title", "fake_probability", "marked_fake"]], hide_index=True, width="stretch")
            st.download_button("Download results", out.to_csv(index=False).encode("utf-8"),
                               "scored_postings.csv", "text/csv")
