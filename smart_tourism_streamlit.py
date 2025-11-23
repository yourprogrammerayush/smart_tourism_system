# smart_tourism_streamlit.py
# Run: streamlit run smart_tourism_streamlit.py
# NOTE: this imports your main system from main2.py (so main2.py must be in the same folder)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import base64
import time

# try to import your main system (main2.py)
try:
    from main2 import SmartTourismSystem, Config, WeatherAPI, TravelChatbot, RiskAnalyzer, UserProfileLearner
except Exception as e:
    st.error("Failed to import main2.py. Make sure main2.py exists in the same directory.\n\n" + str(e))
    st.stop()

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="Smart Tourism — Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------
# Custom CSS for styling
# ---------------------------
st.markdown(
    """
    <style>
    /* Fonts & base */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    /* Header gradient */
    .header {
        background: linear-gradient(90deg, #0066FF 0%, #00C2FF 50%, #6EF3A0 100%);
        padding: 28px 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 18px;
    }
    .subheader {
        color: rgba(255,255,255,0.9);
        margin-top: 6px;
    }

    /* Card */
    .card {
        border-radius: 12px;
        padding: 14px;
        background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02));
        box-shadow: 0 6px 20px rgba(10, 10, 10, 0.05);
        border: 1px solid rgba(255,255,255,0.03);
    }

    /* Recommendation badge */
    .badge {
        background: linear-gradient(90deg,#FF7A18,#AF002D);
        color: white;
        padding: 6px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 12px;
    }

    /* small help text */
    .muted { color: #9AA5B1; font-size: 13px; }

    /* hover effect on cards */
    .card:hover { transform: translateY(-4px); transition: all 0.18s ease; }

    /* Hide Streamlit default menu items */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Helper UI functions
# ---------------------------
def download_link(df: pd.DataFrame, filename: str):
    """Return a link to download a dataframe as csv"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">⬇️ Download CSV</a>'
    return href

def small_card(title, value, delta=None, help_text=None):
    """Simple metric card using st.markdown block"""
    delta_txt = f"<div style='color: #10B981; font-weight:700'>{delta}</div>" if delta else ""
    help_html = f"<div class='muted'>{help_text}</div>" if help_text else ""
    st.markdown(
        f"""
        <div class="card">
            <div style="font-size:14px; color:#98A6B3">{title}</div>
            <div style="font-size:20px; font-weight:700; margin-top:6px">{value}</div>
            {delta_txt}
            {help_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

def rec_card(dest, score, meta=None):
    """Recommendation card with badge"""
    meta_html = ""
    if meta:
        meta_html = "<div style='font-size:13px; color:#8b98a6; margin-top:8px'>"
        if meta.get("type"): meta_html += f"Type: {meta['type'].title()} &nbsp; • &nbsp;"
        if meta.get("cost_level"): meta_html += f"Cost: {meta['cost_level']}"
        meta_html += "</div>"
    st.markdown(
        f"""
        <div class='card' style='display:flex; justify-content:space-between; align-items:center;'>
            <div>
                <div style='font-weight:700; font-size:16px'>{dest}</div>
                {meta_html}
            </div>
            <div style='text-align:right'>
                <div class='badge'>{score:.2f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------
# Initialize / cache heavy system
# ---------------------------
@st.cache_resource(show_spinner=True)
def init_system():
    s = SmartTourismSystem()
    s.initialize()   # generates data and trains models once
    return s

with st.spinner("Booting SmartTourism system... (this runs once per session)"):
    system = init_system()

# helper instances
weather_api = WeatherAPI()
chatbot = TravelChatbot()
risk_engine = RiskAnalyzer()
profile_learner = UserProfileLearner()

demand_df = system.demand_data.copy()
reviews_df = system.reviews_data.copy()
attr_df = system.attractions_data.copy()

# ---------------------------
# Header
# ---------------------------
st.markdown(
    f"""
    <div class="header">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <div>
            <div style="font-size:20px; font-weight:800">🌍 Smart Tourism Recommender</div>
            <div class="subheader">AI-powered recommendations • demand forecasting • live weather & risk</div>
        </div>
        <div style="text-align:right">
            <div style="font-size:12px; color:rgba(255,255,255,0.9)">Author: <b>Ayush Jha</b></div>
            <div style="font-size:12px; color:rgba(255,255,255,0.9)">IILM University • Batch 1CSE-34</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.markdown("## 🛠 Controls")
tab = st.sidebar.radio("Go to", ["Home", "Forecast", "Recommendations", "Destination", "Weather & Risk", "Chatbot", "Data & Export", "Settings"])

st.sidebar.markdown("---")
st.sidebar.markdown("**Quick Links**")
st.sidebar.markdown("- CLI: `python main2.py`")
st.sidebar.markdown("- Streamlit UI: this page")
st.sidebar.markdown(download_link(demand_df, "demand_data.csv"), unsafe_allow_html=True)
st.sidebar.markdown(download_link(reviews_df, "reviews_data.csv"), unsafe_allow_html=True)

# ---------------------------
# HOME
# ---------------------------
if tab == "Home":
    st.markdown("### ✨ Overview & Quick Stats")
    cols = st.columns([1.6, 1, 1, 1])
    with cols[0]:
        st.markdown("#### Snapshot")
        small_card("Destinations", f"{len(Config.DESTINATIONS)}", help_text="Number of tracked destinations")
        small_card("Historical Records", f"{len(demand_df):,}", help_text="Monthly records generated")
    with cols[1]:
        small_card("Avg Visitors (median)", f"{int(demand_df['visitors'].median()):,}")
    with cols[2]:
        small_card("Avg Review Rating", f"{reviews_df['rating'].mean():.2f}/5")
    with cols[3]:
        small_card("Models Trained", "RandomForest + GB + SVD", help_text="Demand forecasting & Recommender models")

    st.markdown("---")
    st.markdown("### 🌟 Top Destinations (by median visitors)")
    topd = demand_df.groupby("destination")["visitors"].median().sort_values(ascending=False).reset_index()
    for _, row in topd.head(5).iterrows():
        rec_card(row['destination'], float(row['visitors'])/10000, meta=attr_df.set_index('destination').loc[row['destination']].to_dict())

# ---------------------------
# FORECAST
# ---------------------------
elif tab == "Forecast":
    st.markdown("## 🔮 Demand Forecasting")
    left, right = st.columns([2,1])
    with left:
        dest = st.selectbox("Choose destination", Config.DESTINATIONS)
        year = st.number_input("Year", min_value=2021, max_value=2035, value=2025)
        month = st.slider("Month", 1, 12, value=1)
        avg_temp = st.number_input("Avg Temperature (°C)", value=float(demand_df['avg_temp'].median()))
        rainfall = st.number_input("Rainfall (mm)", value=float(demand_df['rainfall'].median()))
        festival = st.checkbox("Festival / Event in month", value=False)
        if st.button("Predict Visitors"):
            pred, details = system.forecaster.predict(year, month, dest, avg_temp=avg_temp, rainfall=rainfall, has_festival=int(festival))
            st.success(f"Predicted visitors: **{pred:,}** (confidence: {details['confidence']})")
            st.write("Model breakdown:", details)
            # risk
            weather = weather_api.get_weather(*Config.WEATHER_COORDS[dest])
            risk = risk_engine.compute_risk(pred, weather)
            st.metric(label="Crowd Risk Score (0-100)", value=risk)

    with right:
        st.markdown("### Historical Trend")
        df_plot = demand_df[demand_df['destination'] == dest].sort_values("date")
        if df_plot.empty:
            st.info("No historical data for this destination.")
        else:
            fig = px.line(df_plot, x="date", y="visitors", title=f"{dest} — Monthly visitors", markers=True)
            fig.update_layout(margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Seasonality (boxplot by month)")
        fig2 = px.box(demand_df[demand_df['destination']==dest], x="month", y="visitors", points="outliers")
        st.plotly_chart(fig2, use_container_width=True)

# ---------------------------
# RECOMMENDATIONS
# ---------------------------
elif tab == "Recommendations":
    st.markdown("## 🎯 Personalized Recommendations")
    c1, c2 = st.columns([2,1])
    with c1:
        user_id = st.text_input("User ID (optional)")
        pref_type = st.selectbox("Preferred type", ["", "beach","mountain","heritage","spiritual","nature","adventure"])
        pref_budget = st.selectbox("Budget (1 low - 3 high)", [1,2,3], index=2)
        k = st.slider("How many results", 1, 8, 5)
        if st.button("Get Recommendations"):
            prefs = {"type": pref_type, "budget": pref_budget}
            recs = system.recommender.hybrid_recommend(user_id=user_id if user_id else None, preferences=prefs, top_k=k)
            if not recs:
                st.info("No collaborative suggestions for this user — showing top content matches.")
                recs = system.recommender.get_content_recommendations(prefs, top_k=k)
            st.markdown("### Results")
            for dest, score in recs:
                meta = attr_df[attr_df['destination']==dest].to_dict('records')
                meta = meta[0] if meta else {}
                rec_card(dest, score, meta)
    with c2:
        st.markdown("### Recommendation Explanation")
        st.markdown("- **Hybrid score** = 60% collaborative + 40% content match.")
        st.markdown("- Content match considers `type` and `cost level`.")
        st.markdown("- Use a known `user_id` to leverage collaborative filtering.")

# ---------------------------
# DESTINATION INSIGHTS
# ---------------------------
elif tab == "Destination":
    st.markdown("## 📈 Destination Insights & Reviews")
    dest = st.selectbox("Destination", Config.DESTINATIONS)
    insights = system.analyze_destination(dest)
    if insights is None:
        st.info("No insights available.")
    else:
        col1, col2 = st.columns([2,1])
        with col1:
            st.metric("Average Rating", f"{insights['avg_rating']:.2f}/5")
            st.metric("Number of Reviews", int(insights['num_reviews']))
            st.metric("Positive Ratio", f"{insights['positive_ratio']*100:.1f}%")
            st.markdown("### Recent Reviews")
            sample = reviews_df[reviews_df['destination']==dest].sort_values("review_date", ascending=False).head(8)
            for _, r in sample.iterrows():
                st.write(f"**{r['user_id']}** — ⭐ {r['rating']} — {r['review']}")
        with col2:
            # Pie chart for sentiments
            sent = reviews_df[reviews_df['destination']==dest]['sentiment'].value_counts().reset_index()
            if not sent.empty:
                fig = px.pie(sent, names='index', values='sentiment', title="Sentiment distribution")
                st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# WEATHER & RISK
# ---------------------------
elif tab == "Weather & Risk":
    st.markdown("## ⛅ Live Weather & Risk Assessment")
    dest = st.selectbox("Destination for weather", Config.DESTINATIONS)
    if st.button("Fetch Weather & Risk"):
        lat, lon = Config.WEATHER_COORDS[dest]
        with st.spinner("Fetching weather..."):
            weather = weather_api.get_weather(lat, lon)
            time.sleep(0.4)
        st.json(weather)
        pred_visitors, _ = system.forecaster.predict(2025, 1, dest)
        risk = risk_engine.compute_risk(pred_visitors, weather)
        st.markdown(f"### Crowd Risk: **{risk}/100**")
        st.metric("Predicted visitors (example)", f"{pred_visitors:,}")

# ---------------------------
# CHATBOT
# ---------------------------
elif tab == "Chatbot":
    st.markdown("## 💬 Travel Assistant")
    q = st.text_input("Ask the travel assistant (e.g. recommend beach for honeymoon)")
    if st.button("Ask") and q:
        resp = chatbot.reply(q)
        st.success(resp)

# ---------------------------
# DATA & EXPORT
# ---------------------------
elif tab == "Data & Export":
    st.markdown("## 🗂 Data Explorer & Export")
    dd = st.selectbox("Dataset", ["Demand","Reviews","Attractions"])
    if dd == "Demand":
        st.dataframe(demand_df.head(500))
        st.markdown(download_link(demand_df, "demand_data.csv"), unsafe_allow_html=True)
    elif dd == "Reviews":
        st.dataframe(reviews_df.head(500))
        st.markdown(download_link(reviews_df, "reviews_data.csv"), unsafe_allow_html=True)
    else:
        st.dataframe(attr_df)
        st.markdown(download_link(attr_df, "attractions.csv"), unsafe_allow_html=True)

# ---------------------------
# SETTINGS
# ---------------------------
elif tab == "Settings":
    st.markdown("## ⚙ Settings")
    st.markdown("- This dashboard is a demo built on top of `main2.py`.")
    st.markdown("- To change destinations, edit `Config.DESTINATIONS` in `main2.py` and restart.")
    if st.button("Re-initialize system (retrain)"):
        with st.spinner("Re-initializing..."):
            # Not ideal to force re-cache clear — use runtime reload
            st.cache_resource.clear()
            time.sleep(1)
            st.experimental_rerun()

# ---------------------------
# Footer
# ---------------------------
st.markdown("<br><hr><div style='text-align:center; color:#9aa5b1'>Smart Tourism Recommender — Streamlit Dashboard • Developed by Ayush Jha</div>", unsafe_allow_html=True)
