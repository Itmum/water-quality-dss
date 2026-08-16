"""
BOD-Free Water Quality Decision Support System
----------------------------------------------
Classifies surface water into CCME water-quality classes using seven
same-day parameters, omitting the five-day BOD5 incubation test.

Author : Itmum Sadiq Rahman (251014016)
Course : CSE 3202 - Artificial Intelligence and Machine Learning Lab
Dept.  : Computer Science and Engineering, University of Liberal Arts Bangladesh
"""

import json
import os

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="BOD-Free Water Quality DSS",
    page_icon="~",
    layout="wide",
)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "wqi_nobod_xgb.json")
META_PATH = os.path.join(HERE, "model", "model_meta.json")

# Colour + guidance per CCME class (best -> worst)
CLASS_INFO = {
    "Excellent": ("#1a7f37", "No action required.",
                  "Water quality is protected with virtually no threat or impairment. "
                  "Maintain the routine monitoring interval."),
    "Good": ("#4b9b3f", "Routine monitoring.",
             "Conditions rarely depart from desirable levels. Continue the normal "
             "sampling schedule; no intervention needed."),
    "Fair": ("#d9a441", "Increase sampling frequency.",
             "Conditions sometimes depart from desirable levels. Shorten the "
             "monitoring interval and check upstream discharge records."),
    "Marginal": ("#d9761f", "Investigate within 48 hours.",
                 "Conditions frequently depart from desirable levels. Dispatch a "
                 "field team, confirm with a full laboratory panel including BOD5, "
                 "and identify likely discharge sources."),
    "Poor": ("#b3261e", "Escalate immediately.",
             "Conditions almost always depart from desirable levels. Treat as a "
             "pollution event: notify the regulator, collect confirmatory samples, "
             "and restrict abstraction or recreational use pending results."),
}

# Physically sensible slider bounds (the model was trained on real ranges,
# but sliders should not offer nonsensical values to an operator)
SLIDER_BOUNDS = {
    "Ammonia (mg/l)":          (0.0, 50.0, 0.01, "NH₃ — ion-selective electrode, minutes"),
    "Dissolved Oxygen (mg/l)": (0.0, 20.0, 0.1,  "DO — optical/luminescent probe, seconds"),
    "Orthophosphate (mg/l)":   (0.0, 15.0, 0.01, "PO₄³⁻ — colourimetric field kit, ~10 min"),
    "pH (ph units)":           (4.0, 11.0, 0.01, "pH — glass electrode, seconds"),
    "Temperature (cel)":       (-2.0, 40.0, 0.1, "Temp — thermistor, seconds"),
    "Nitrogen (mg/l)":         (0.0, 40.0, 0.01, "TN — ion-selective electrode, minutes"),
    "Nitrate (mg/l)":          (0.0, 35.0, 0.01, "NO₃⁻ — ion-selective electrode, minutes"),
}

PRESETS = {
    "Clean upland river": {
        "Ammonia (mg/l)": 0.03, "Dissolved Oxygen (mg/l)": 11.2,
        "Orthophosphate (mg/l)": 0.02, "pH (ph units)": 7.6,
        "Temperature (cel)": 9.5, "Nitrogen (mg/l)": 1.2, "Nitrate (mg/l)": 2.1,
    },
    "Agricultural lowland stream": {
        "Ammonia (mg/l)": 0.28, "Dissolved Oxygen (mg/l)": 9.4,
        "Orthophosphate (mg/l)": 0.35, "pH (ph units)": 7.9,
        "Temperature (cel)": 13.0, "Nitrogen (mg/l)": 8.5, "Nitrate (mg/l)": 7.8,
    },
    "Urban river near outfall": {
        "Ammonia (mg/l)": 3.10, "Dissolved Oxygen (mg/l)": 6.2,
        "Orthophosphate (mg/l)": 1.85, "pH (ph units)": 7.4,
        "Temperature (cel)": 16.5, "Nitrogen (mg/l)": 12.0, "Nitrate (mg/l)": 9.0,
    },
    "Industrial effluent": {
        "Ammonia (mg/l)": 21.0, "Dissolved Oxygen (mg/l)": 3.1,
        "Orthophosphate (mg/l)": 4.20, "pH (ph units)": 7.1,
        "Temperature (cel)": 19.0, "Nitrogen (mg/l)": 24.0, "Nitrate (mg/l)": 4.5,
    },
}


@st.cache_resource
def load_model():
    """Load the trained booster.

    The native Booster API is used rather than the XGBClassifier wrapper so that
    scikit-learn is not required at runtime. This keeps the deployed container
    small and avoids source builds on Python versions that lack sklearn wheels.
    """
    with open(META_PATH) as fh:
        meta = json.load(fh)
    booster = xgb.Booster()
    booster.load_model(MODEL_PATH)
    return booster, meta


def classify(booster, meta, values):
    x = np.array([[values[f] for f in meta["features"]]], dtype=np.float32)
    dmat = xgb.DMatrix(x, feature_names=meta["features"])
    proba = booster.predict(dmat)[0]
    idx = int(np.argmax(proba))
    return meta["classes"][idx], proba


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
booster, meta = load_model()

st.title("BOD-Free Water Quality Decision Support System")
st.markdown(
    "Classifies surface water into **CCME water-quality classes** from seven "
    "same-day measurements, deliberately omitting the five-day BOD\u2085 incubation test."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", "XGBoost")
c2.metric("Test accuracy", f"{meta['accuracy']*100:.2f}%")
c3.metric("Macro-F1", f"{meta['macro_f1']:.4f}")
c4.metric("Turnaround", "Same day", delta="-5 days", delta_color="normal")

st.divider()

# --------------------------------------------------------------------------
# Sidebar: inputs
# --------------------------------------------------------------------------
st.sidebar.header("Sample measurements")

preset = st.sidebar.selectbox(
    "Load a preset scenario", ["-- manual entry --"] + list(PRESETS.keys())
)
base = PRESETS.get(preset, meta["defaults"])

values = {}
for feat in meta["features"]:
    lo, hi, step, helptext = SLIDER_BOUNDS[feat]
    default = float(np.clip(base.get(feat, meta["defaults"][feat]), lo, hi))
    values[feat] = st.sidebar.slider(
        feat, min_value=lo, max_value=hi, value=default, step=step, help=helptext
    )

st.sidebar.divider()
st.sidebar.caption(
    "Trained on 100,000 class-balanced records from the England subset of the "
    "surface water quality dataset of Karim et al. (2025), Scientific Data."
)

# --------------------------------------------------------------------------
# Main: prediction
# --------------------------------------------------------------------------
label, proba = classify(booster, meta, values)
colour, action, guidance = CLASS_INFO[label]
confidence = float(np.max(proba))

left, right = st.columns([1.1, 1])

with left:
    st.markdown(
        f"""
        <div style="background:{colour};padding:22px 24px;border-radius:12px;color:white;">
          <div style="font-size:0.85rem;opacity:.85;letter-spacing:.08em;">
            PREDICTED WATER QUALITY CLASS
          </div>
          <div style="font-size:2.6rem;font-weight:700;line-height:1.15;">{label}</div>
          <div style="font-size:1.0rem;opacity:.95;">Confidence {confidence*100:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader(f"Recommended action: {action}")
    st.write(guidance)

    if confidence < 0.60:
        st.warning(
            "Low confidence. The sample sits near a class boundary — confirm with a "
            "full laboratory panel, including BOD\u2085, before acting."
        )

with right:
    st.subheader("Class probabilities")
    prob_df = pd.DataFrame(
        {"Class": meta["classes"], "Probability": proba}
    ).set_index("Class").loc[["Excellent", "Good", "Fair", "Marginal", "Poor"]]
    st.bar_chart(prob_df, height=260)

st.divider()

with st.expander("How this system works, and what it cannot do"):
    st.markdown(
        """
**The trade-off.** The CCME Water Quality Index is normally computed from eight
parameters, one of which — five-day biochemical oxygen demand (BOD\u2085) — requires a
five-day incubation by definition. A model given all eight parameters reproduces the
index almost perfectly (macro-F1 0.9924), but the answer arrives five days late.

Removing BOD\u2085 costs **4.99 percentage points of macro-F1** and returns the answer
the same day. That is the trade-off this system makes explicit.

**Validation.** The result is stable across random, site-wise (48,642 distinct
monitoring sites) and temporal splits, so it is not an artefact of test-set leakage.

**Limitations.**
- Trained on English waterbodies only. Cross-country testing transfers well to
  Ireland, the USA and Canada, but degrades sharply on Chinese coastal bay data.
- The source dataset was median-imputed by its authors; only 20.1% of records are
  fully observed.
- The system predicts the CCME *class*, not the underlying parameter values, and is a
  screening aid — it does not replace accredited laboratory analysis.
        """
    )

st.caption(
    "Itmum Sadiq Rahman · 251014016 · Department of Computer Science and Engineering, "
    "University of Liberal Arts Bangladesh · CSE 3202 Complex Engineering Project"
)
