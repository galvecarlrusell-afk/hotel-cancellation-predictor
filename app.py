import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from utils import (MONTHS, explain_booking, invalid_rows, predicted_label,
                   revenue_at_risk, risk_level, validate_booking)

HERE = Path(__file__).parent

# Modern Slate & Ocean palette
PRIMARY = "#2563EB"       # Royal Blue
SECONDARY = "#0EA5E9"     # Sky Blue
RISK_STYLES = {
    "HIGH":   {"fg": "#BE123C", "bg": "#FFF1F2", "border": "#F43F5E", "bar": "#E11D48", "icon": "🔴"},
    "MEDIUM": {"fg": "#B45309", "bg": "#FFFBEB", "border": "#F59E0B", "bar": "#F59E0B", "icon": "🟠"},
    "LOW":    {"fg": "#047857", "bg": "#ECFDF5", "border": "#10B981", "bar": "#10B981", "icon": "🟢"},
}
ROW_COLORS = {
    "HIGH":   "background-color: #FFF1F2; color: #9F1239; font-weight: 600",
    "MEDIUM": "background-color: #FFFBEB; color: #92400E; font-weight: 600",
    "LOW":    "background-color: #ECFDF5; color: #065F46; font-weight: 600",
}

# Human-readable labels for charts
FEATURE_LABELS = {
    "no_of_adults": "Adults",
    "no_of_children": "Children",
    "no_of_weekend_nights": "Weekend Nights",
    "no_of_week_nights": "Week Nights",
    "type_of_meal_plan": "Meal Plan",
    "required_car_parking_space": "Parking Requested",
    "room_type_reserved": "Room Type",
    "lead_time": "Lead Time (Days)",
    "arrival_month": "Arrival Month",
    "market_segment_type": "Booking Channel",
    "repeated_guest": "Repeat Guest",
    "no_of_previous_cancellations": "Past Cancellations",
    "no_of_previous_bookings_not_canceled": "Past Kept Bookings",
    "avg_price_per_room": "Price per Night",
    "no_of_special_requests": "Special Requests",
}

def pretty_feature(f):
    """Readable chart label, including one-hot columns such as market_segment_type_Online."""
    if f in FEATURE_LABELS:
        return FEATURE_LABELS[f]
    for key, label in FEATURE_LABELS.items():
        if f.startswith(key + "_"):
            return f"{label}: {f[len(key) + 1:].replace('_', ' ')}"
    return f


st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨", layout="wide")

st.markdown("""
<style>
.block-container { padding-top: 1.75rem; padding-bottom: 2.5rem; max-width: 1180px; }

/* Clean modern header */
.hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
    padding: 1.6rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.4rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
}
.hero h1 { color: #FFFFFF; margin: 0; font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em; }
.hero p  { color: #CBD5E1; margin: 0.35rem 0 0 0; font-size: 0.98rem; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"] { color: #64748B; font-weight: 600; font-size: 0.85rem; }
[data-testid="stMetricValue"] { color: #0F172A; font-weight: 700; }

/* Form section headers */
.section-label {
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #475569;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 6px;
    margin-bottom: 12px;
}

/* Unified risk result banner */
.risk-banner {
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    border-left: 6px solid;
    margin: 1rem 0 1.25rem 0;
}
.risk-banner-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}
.risk-title { font-size: 1.25rem; font-weight: 700; margin: 0; }
.risk-pill {
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #FFFFFF;
}
.risk-action { margin: 0.5rem 0 0 0; font-size: 0.98rem; }

/* Tabs & buttons */
button[data-baseweb="tab"] { font-weight: 600; font-size: 0.95rem; }
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    border-radius: 10px;
    font-weight: 600;
}
[data-testid="stSidebar"] { border-right: 1px solid #E2E8F0; }
</style>

<div class="hero">
  <h1>🏨 Hotel Cancellation Predictor</h1>
  <p>Spot high-risk reservations early, estimate revenue at risk, and decide when to follow up.</p>
</div>
""", unsafe_allow_html=True)

# ---------- load saved models once ----------
if not (HERE / "models" / "info.json").exists():
    st.error("No trained models found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_everything():
    info = json.loads((HERE / "models" / "info.json").read_text())
    models = {m["label"]: joblib.load(HERE / m["file"]) for m in info["models"]}
    return info, models


@st.cache_data
def read_results(name):
    return pd.read_csv(HERE / "results" / name)


info, models = load_everything()
names = list(models)

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    currency = st.selectbox(
        "Currency symbol",
        ["€", "₱", "$", ""],
        index=0,
        help="Changes display only; the dataset does not specify a currency.",
    )
    choice = st.selectbox("Prediction model", names, index=names.index(info["best_model"]))
    model = models[choice]
    st.caption(f"Recommended model: **{info['best_model']}**")

    st.divider()
    st.markdown("### 🎯 Risk Thresholds")
    medium_cut = st.slider("Medium risk starts at", 0.05, 0.85, 0.35, 0.05, format="%.2f")
    high_cut = st.slider(
        "High risk starts at",
        float(medium_cut) + 0.05,
        0.95,
        min(max(0.60, float(medium_cut) + 0.05), 0.95),
        0.05,
        format="%.2f",
    )
    st.caption(
        f"🟢 **Low:** < {medium_cut:.0%}  \n"
        f"🟠 **Medium:** {medium_cut:.0%} – {high_cut:.0%}  \n"
        f"🔴 **High:** ≥ {high_cut:.0%}"
    )

    st.divider()
    st.caption("Predictions are automated estimates based on historical hotel data, not guarantees.")


def money(x):
    return f"{currency}{x:,.0f}"


def predict_p(df, m=None):
    """Cancellation probability for each row of df."""
    return (m or model).predict_proba(df[info["columns"]])[:, 1]


def level_of(p):
    return risk_level(p, medium_cut, high_cut)


def render_risk_banner(p, level, action):
    s = RISK_STYLES[level]
    verdict = predicted_label(p)
    st.markdown(f"""
    <div class="risk-banner" style="background:{s['bg']}; border-color:{s['border']}; color:{s['fg']};">
        <div class="risk-banner-top">
            <div class="risk-title">{s['icon']} {verdict} ({p:.1%} chance of cancellation)</div>
            <span class="risk-pill" style="background:{s['bar']};">{level} RISK</span>
        </div>
        <p class="risk-action"><strong>Suggested next step:</strong> {action}</p>
    </div>
    """, unsafe_allow_html=True)


tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Single Booking",
    "📂 Batch Upload (CSV)",
    "📊 Data Insights",
    "🧪 Model Performance",
])

# ---------- single booking ----------
DEFAULTS = {
    "adults": 2, "children": 0, "weekend": 1, "week": 2, "lead": 60, "month": "June",
    "price": 100.0, "requests": 0, "prev_c": 0, "prev_nc": 0,
    "meal": info["categories"]["type_of_meal_plan"][0],
    "room": info["categories"]["room_type_reserved"][0],
    "segment": "Offline" if "Offline" in info["categories"]["market_segment_type"]
               else info["categories"]["market_segment_type"][0],
    "parking": False, "repeated": False,
}
PRESETS = {
    "low": {**DEFAULTS, "lead": 30, "requests": 2, "segment": "Corporate", "price": 80.0,
            "repeated": True, "prev_nc": 2, "parking": True},
    "high": {**DEFAULTS, "lead": 130, "requests": 0, "price": 115.0, "month": "September",
             "week": 3, "weekend": 1, "segment": "Online"},
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def load_preset(name):
    for k, v in (PRESETS[name] if name != "reset" else DEFAULTS).items():
        st.session_state[k] = v


with tab1:
    st.caption("Quickly test the predictor with a sample booking or enter your own details below.")
    b1, b2, b3, _ = st.columns([1.2, 1.2, 0.9, 2.7])
    b1.button("🟢 Low-risk example", on_click=load_preset, args=("low",), width="stretch")
    b2.button("🔴 High-risk example", on_click=load_preset, args=("high",), width="stretch")
    b3.button("↺ Reset", on_click=load_preset, args=("reset",), width="stretch")

    with st.form("booking_form"):
        c1, c2, c3 = st.columns(3, gap="large")

        with c1:
            st.markdown('<div class="section-label">1. Stay Details</div>', unsafe_allow_html=True)
            month_name = st.selectbox("Arrival month", MONTHS, key="month")
            lead = st.number_input("Days booked in advance (lead time)", 0, 800, key="lead",
                                   help="Longer lead times generally carry higher cancellation risk.")
            weekend = st.number_input("Weekend nights (Fri–Sat)", 0, 20, key="weekend")
            week = st.number_input("Week nights (Sun–Thu)", 0, 40, key="week")
            adults = st.number_input("Adults", 0, 10, key="adults", help="At least 1 adult is required.")
            children = st.number_input("Children", 0, 10, key="children")

        with c2:
            st.markdown('<div class="section-label">2. Room & Pricing</div>', unsafe_allow_html=True)
            price = st.number_input("Price per night", 0.0, 1000.0, key="price")
            room = st.selectbox("Room type", info["categories"]["room_type_reserved"], key="room")
            meal = st.selectbox("Meal plan", info["categories"]["type_of_meal_plan"], key="meal")
            segment = st.selectbox("Booking channel", info["categories"]["market_segment_type"], key="segment")
            requests = st.number_input("Special requests", 0, 10, key="requests",
                                       help="Guests with special requests are usually more committed.")
            parking = int(st.checkbox("Requires car parking", key="parking"))

        with c3:
            st.markdown('<div class="section-label">3. Guest History</div>', unsafe_allow_html=True)
            repeated = int(st.checkbox("Repeat guest", key="repeated"))
            prev_c = st.number_input("Past cancellations", 0, 50, key="prev_c")
            prev_nc = st.number_input("Past kept bookings", 0, 100, key="prev_nc")

        submitted = st.form_submit_button("Predict Cancellation Risk", type="primary", width="stretch")

    if submitted:
        problems = validate_booking(adults, weekend, week, price)
        if problems:
            for msg in problems:
                st.error(msg)
        else:
            month = MONTHS.index(month_name) + 1
            row = pd.DataFrame([{
                "no_of_adults": adults, "no_of_children": children,
                "no_of_weekend_nights": weekend, "no_of_week_nights": week,
                "type_of_meal_plan": meal, "required_car_parking_space": parking,
                "room_type_reserved": room, "lead_time": lead, "arrival_month": month,
                "market_segment_type": segment, "repeated_guest": repeated,
                "no_of_previous_cancellations": prev_c,
                "no_of_previous_bookings_not_canceled": prev_nc,
                "avg_price_per_room": price, "no_of_special_requests": requests,
            }])
            p = float(predict_p(row)[0])
            level, action = level_of(p)
            nights = weekend + week
            value = price * nights

            render_risk_banner(p, level, action)
            st.progress(p)

            m1, m2, m3 = st.columns(3)
            m1.metric("Cancellation probability", f"{p:.1%}")
            m2.metric("Total booking value", money(value))
            m3.metric("Estimated revenue at risk", money(revenue_at_risk(price, nights, p)))

            st.divider()
            left, right = st.columns(2, gap="large")
            with left:
                st.markdown("#### What is driving this score?")
                why = explain_booking(predict_p, row[info["columns"]], info["reference"])
                if why.empty:
                    st.info("This booking closely matches a typical reservation.")
                else:
                    why["Factor"] = why["feature"].map(lambda f: pretty_feature(f))
                    why["Impact (pts)"] = (why["effect"] * 100).round(1)
                    st.bar_chart(why.set_index("Factor")["Impact (pts)"], horizontal=True, color=PRIMARY)
                    st.caption("Positive values push cancellation risk **up** compared to an average booking; "
                               "negative values pull it **down**.")

            with right:
                st.markdown("#### What-if scenarios")
                scenarios = {
                    "Add 1 special request": {"no_of_special_requests": min(requests + 1, 10)},
                    "Lower room price by 10%": {"avg_price_per_room": round(price * 0.9, 2)},
                }
                if lead > 0:
                    scenarios["Book 30 days closer to arrival"] = {"lead_time": max(lead - 30, 0)}
                rows = []
                for label, change in scenarios.items():
                    scenario_row = row.copy()
                    for col, val in change.items():
                        scenario_row[col] = val
                    p2 = float(predict_p(scenario_row)[0])
                    rows.append({
                        "Scenario": label,
                        "New Risk": f"{p2:.1%}",
                        "Change": f"{(p2 - p) * 100:+.1f} pts",
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption("Shows how the model's estimate responds to single-factor changes.")

            with st.expander("Compare predictions across all 4 models"):
                comp_rows = [
                    {
                        "Model": n,
                        "Probability": f"{float(predict_p(row, m)[0]):.1%}",
                        "Risk Level": level_of(float(predict_p(row, m)[0]))[0],
                    }
                    for n, m in models.items()
                ]
                st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")


# ---------- batch CSV ----------
def run_batch(upload):
    """Validate an uploaded CSV and show predictions."""
    try:
        df = pd.read_csv(upload)
    except Exception:
        st.error("Could not read that file. Please upload a valid CSV.")
        return
    missing = [c for c in info["columns"] if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        return
    df = df[info["columns"]].copy()
    for c in info["numeric"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = invalid_rows(df)
    if bad.any():
        st.warning(f"Skipped {int(bad.sum())} invalid row(s) with missing or out-of-range values.")
    ok = df[~bad].copy()
    if ok.empty:
        st.error("No valid rows found to predict.")
        return

    ok["cancel_probability"] = predict_p(ok).round(3)
    ok["prediction"] = ok["cancel_probability"].apply(predicted_label)
    ok["risk"] = ok["cancel_probability"].apply(lambda p: level_of(p)[0])
    ok["booking_value"] = (ok["avg_price_per_room"] * (
        ok["no_of_weekend_nights"] + ok["no_of_week_nights"])).round(2)
    ok["revenue_at_risk"] = (ok["booking_value"] * ok["cancel_probability"]).round(2)
    ok = ok.sort_values("cancel_probability", ascending=False)

    s1, s2, s3 = st.columns(3)
    s1.metric("Bookings analyzed", f"{len(ok):,}")
    s2.metric("High-risk bookings", f"{int((ok['risk'] == 'HIGH').sum()):,}")
    s3.metric("Total revenue at risk", money(ok["revenue_at_risk"].sum()))

    counts = ok["risk"].value_counts().reindex(["HIGH", "MEDIUM", "LOW"]).fillna(0).astype(int)
    st.markdown("#### Risk breakdown")
    st.bar_chart(
        counts.to_frame().T,
        color=[RISK_STYLES["HIGH"]["bar"], RISK_STYLES["MEDIUM"]["bar"], RISK_STYLES["LOW"]["bar"]],
    )

    show = st.multiselect("Filter by risk level", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])
    view = ok[ok["risk"].isin(show)]
    st.dataframe(view.style.map(lambda v: ROW_COLORS.get(v, ""), subset=["risk"]), width="stretch")
    st.download_button(
        "⬇️ Download filtered predictions (CSV)",
        view.to_csv(index=False),
        "predictions.csv",
        "text/csv",
        type="primary",
    )


with tab2:
    st.markdown("Upload a CSV file of upcoming bookings to score them all at once.")
    template = pd.DataFrame([{c: (info["categories"][c][0] if c in info["categories"] else 1)
                              for c in info["columns"]}])
    col_dl, col_info = st.columns([1.2, 2.8])
    col_dl.download_button(
        "⬇️ Download CSV template",
        template.to_csv(index=False),
        "booking_template.csv",
        "text/csv",
        width="stretch",
    )
    with col_info.expander("View required column names"):
        st.code(", ".join(info["columns"]))

    up = st.file_uploader("Upload bookings CSV", type="csv")
    if up is not None:
        run_batch(up)


# ---------- data insights ----------
with tab3:
    st.info(
        f"Historical cancellation rate across the training data is **{info['canceled_share']:.1%}**. "
        "Charts below show how cancellation rates vary across key booking factors."
    )
    ins = {
        "Lead Time": "insights_lead_time.csv",
        "Booking Channel": "insights_segment.csv",
        "Special Requests": "insights_requests.csv",
        "Arrival Month": "insights_month.csv",
    }
    cols = st.columns(2, gap="large")
    for i, (title, file) in enumerate(ins.items()):
        data = read_results(file)
        with cols[i % 2]:
            st.markdown(f"#### {title}")
            plot = data.copy()
            plot["group"] = plot["group"].astype(str)
            if title == "Arrival Month":            # 1..12 -> Jan..Dec
                plot["group"] = [MONTHS[int(g) - 1][:3] for g in plot["group"]]
            order = list(plot["group"])             # keep the natural order, not A-Z
            bars = alt.Chart(plot).mark_bar(
                color=PRIMARY, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("group:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("cancel_rate:Q", title="Cancelled", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                tooltip=[alt.Tooltip("group:N", title=title),
                         alt.Tooltip("cancel_rate:Q", title="Cancelled", format=".1%"),
                         alt.Tooltip("bookings:Q", title="Bookings", format=",")])
            labels = bars.mark_text(dy=-8, fontSize=12).encode(
                text=alt.Text("cancel_rate:Q", format=".0%"))
            st.altair_chart((bars + labels).properties(width="container", height=280))
            st.caption("Bookings: " + ", ".join(
                f"{g} ({n:,})" for g, n in zip(data["group"], data["bookings"])))
    st.caption("Note: These patterns reflect historical hotel data and do not prove cause and effect.")


# ---------- model results ----------
with tab4:
    st.markdown(
        f"Models were trained on **{info['rows_used']:,} cleaned bookings** "
        f"({info['canceled_share']:.1%} cancelled) and evaluated on a 20% holdout test set."
    )
    comp = read_results("model_comparison.csv")
    mrow = comp[comp["Model"] == choice].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{choice} Recall", f"{mrow['Recall']:.0%}")
    k2.metric("Precision", f"{mrow['Precision']:.0%}")
    k3.metric("F1 Score", f"{mrow['F1']:.2f}")
    k4.metric("ROC-AUC", f"{mrow['ROC-AUC']:.2f}")

    with st.expander("What do these metrics mean? (Plain-English guide)"):
        st.markdown(
            f"- **Recall ({mrow['Recall']:.0%}):** Out of every 100 bookings that actually cancel, "
            f"{choice} catches about **{mrow['Recall'] * 100:.0f}**.\n"
            f"- **Precision ({mrow['Precision']:.0%}):** Out of every 100 bookings flagged as 'will cancel', "
            f"about **{mrow['Precision'] * 100:.0f}** actually cancel.\n"
            f"- **F1 ({mrow['F1']:.2f}):** A single score balancing recall and precision.\n"
            f"- **ROC-AUC ({mrow['ROC-AUC']:.2f}):** How well the model separates cancelled bookings from "
            "kept ones (0.50 = random guess, 1.00 = perfect)."
        )

    st.markdown("#### Test-set comparison")
    st.dataframe(comp, hide_index=True, width="stretch")

    with st.expander("5-fold cross-validation results (mean ± std)"):
        st.dataframe(read_results("cv_results.csv"), hide_index=True, width="stretch")

    if (HERE / "results" / "time_based_results.csv").exists():
        tb = read_results("time_based_results.csv")
        full = tb[tb["Features"] == "All 15"]
        st.markdown("#### Random split vs. time-based test")
        f1 = full.pivot(index="Model", columns="Evaluation", values="F1")
        f1 = f1.drop(index="Baseline (always Not Canceled)", errors="ignore")
        models_order = [m for m in ["Logistic Regression", "KNN", "Random Forest", "Gradient Boosting"]
                        if m in f1.index]
        long = f1.reset_index().melt(id_vars="Model", var_name="Evaluation", value_name="F1")
        long["Evaluation"] = long["Evaluation"].replace(
            {"Random": "Random split", "Time-based": "Time-based split"})
        base = alt.Chart(long).encode(
            x=alt.X("Model:N", sort=models_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Evaluation:N",
            y=alt.Y("F1:Q", title="F1 score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Evaluation:N", legend=alt.Legend(title=None, orient="bottom"),
                            scale=alt.Scale(domain=["Random split", "Time-based split"],
                                            range=[PRIMARY, SECONDARY])))
        bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        vals = base.mark_text(dy=-8, fontSize=12).encode(text=alt.Text("F1:Q", format=".2f"))
        st.altair_chart((bars + vals).properties(width="container", height=300))
        rf = full[full["Model"] == "Random Forest"].set_index("Evaluation")["Recall"]
        if {"Random", "Time-based"} <= set(rf.index):
            st.caption(
                f"Testing on future bookings is closer to real-world use and scores lower "
                f"(Random Forest recall {rf['Random']:.2f} → {rf['Time-based']:.2f}), "
                "highlighting why models should be retrained periodically."
            )
        with st.expander("Full time-based evaluation table"):
            st.dataframe(tb, hide_index=True, width="stretch")

    slug = next(m["slug"] for m in info["models"] if m["label"] == choice)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"#### Confusion Matrix ({choice})")
        st.image(str(HERE / "results" / f"confusion_{slug}.png"), width="stretch")
    with right:
        st.markdown("#### Top Factors (Random Forest)")
        fi = read_results("feature_importance.csv").copy()
        fi["Factor"] = fi["feature"].map(lambda f: pretty_feature(f))
        fi = fi.sort_values("importance", ascending=False).head(10)
        fi_order = list(fi["Factor"])
        fb = alt.Chart(fi).encode(
            y=alt.Y("Factor:N", sort=fi_order, title=None),
            x=alt.X("importance:Q", title="Importance", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, float(fi["importance"].max()) * 1.2])))
        fbars = fb.mark_bar(color=PRIMARY, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        flabels = fb.mark_text(align="left", dx=5, fontSize=12).encode(
            text=alt.Text("importance:Q", format=".1%"))
        st.altair_chart((fbars + flabels).properties(width="container", height=320))

    with st.expander("ROC & Precision-Recall Curves"):
        c1, c2 = st.columns(2)
        c1.image(str(HERE / "results" / "roc_curves.png"), caption="ROC curves", width="stretch")
        c2.image(str(HERE / "results" / "pr_curves.png"), caption="Precision-recall curves", width="stretch")