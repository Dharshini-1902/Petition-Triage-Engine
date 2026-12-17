import os
import uuid
from html import escape

import joblib
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Configuration ----------
st.set_page_config(
    page_title="Petition Triage Engine",
    page_icon="🏛️",
    layout="wide",
)

CSV_FILE = "dataset/submitted_complaints.csv"
DATA_FILE = "dataset/complaints.csv"
SIMILARITY_THRESHOLD = 0.65
COLUMNS = [
    "Complaint_ID", "Complaint", "Department", "Urgency",
    "Similar_Status", "Existing_Complaint", "Similarity_Score", "Submitted_By",
]
NAVY, BLUE, RED, AMBER, GREEN = "#14324F", "#1F4E79", "#B42318", "#B54708", "#067647"
URGENCY_COLORS = {"high": RED, "medium": AMBER, "low": GREEN}

# ---------- Users and roles (demo accounts only) ----------
USERS = {
    "citizen": {"password": "citizen123", "role": "Citizen"},
    "officer": {"password": "officer123", "role": "Officer"},
    "admin": {"password": "admin123", "role": "Admin"},
}
ROLE_PAGES = {
    "Citizen": ["Submit complaint", "Track complaint"],
    "Officer": ["Dashboard", "Track complaint"],
    "Admin": ["Dashboard", "Submit complaint", "Track complaint"],
}

# ---------- Theme ----------
st.markdown("""
<style>
.stApp { background: #FFFFFF; color: #212529; color-scheme: light; font-family: Arial, "Noto Sans", sans-serif; }
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.block-container { max-width: 1150px; padding-top: 1rem; }
h1, h2, h3 { color: #0B3D6E !important; }
h3 { border-bottom: 2px solid #E87722; padding-bottom: 6px; }
[data-testid="stMain"] label, [data-testid="stMain"] label p, [data-testid="stText"] { color: #212529 !important; }
[data-testid="stMain"] textarea, [data-testid="stMain"] input { background: #FFFFFF !important; color: #212529 !important; }
.top-bar { background: #212529; color: #FFFFFF; font-size: 13px; padding: 6px 14px; }
.tricolour { height: 5px; background: linear-gradient(90deg, #FF9933 33.3%, #FFFFFF 33.3% 66.6%, #138808 66.6%); }
.masthead { display: flex; align-items: center; gap: 16px; padding: 18px 8px; }
.seal { font-size: 46px; line-height: 1; }
.masthead .title { color: #0B3D6E; font-size: 26px; font-weight: 700; }
.masthead .sub { color: #555F6B; font-size: 14px; }
[data-testid="stRadio"] { background: #0B3D6E; padding: 10px 16px; border-bottom: 4px solid #E87722; width: 100%; }
[data-testid="stRadio"] [role="radiogroup"] { gap: 32px; }
[data-testid="stMain"] [data-testid="stRadio"] label p { color: #FFFFFF !important; font-weight: 700; }
.metric-card, .info-panel { background: #F4F7FB; border: 1px solid #C9D5E3; border-top: 4px solid #0B3D6E; padding: 16px 18px; margin-bottom: 8px; }
.metric-label { color: #444F5C; font-size: 13px; font-weight: 700; }
.metric-number { font-size: 28px; font-weight: 700; margin-top: 6px; overflow-wrap: anywhere; }
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
    background: #0B3D6E; color: #FFFFFF; border: none; border-radius: 3px; font-weight: 700; padding: 10px 22px; }
div.stButton > button:hover, div.stDownloadButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background: #E87722; color: #FFFFFF; }
[data-testid="stForm"] { border: 1px solid #C9D5E3; border-radius: 3px; background: #F9FBFD; }
.site-footer { background: #0B3D6E; color: #FFFFFF; text-align: center; font-size: 13px; padding: 16px; margin-top: 36px; border-top: 4px solid #E87722; }
</style>
""", unsafe_allow_html=True)


# ---------- Models and data ----------
@st.cache_resource
def load_models():
    return (
        joblib.load("models/department_model.pkl"),
        joblib.load("models/urgency_model.pkl"),
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"),
    )


@st.cache_data
def load_reference_complaints():
    return pd.read_csv(DATA_FILE)["complaint"].dropna().astype(str).tolist()


@st.cache_resource
def create_embeddings(_model, complaint_list):
    return _model.encode(complaint_list)


department_model, urgency_model, similarity_model = load_models()
complaints = load_reference_complaints()
embeddings = create_embeddings(similarity_model, complaints)


def load_submitted_data():
    if not os.path.exists(CSV_FILE):
        return pd.DataFrame(columns=COLUMNS)
    data = pd.read_csv(CSV_FILE, dtype={"Complaint_ID": str})
    for column in COLUMNS:
        if column not in data.columns:
            data[column] = ""
    data["Existing_Complaint"] = data["Existing_Complaint"].fillna("None")
    return data[COLUMNS]


def save_complaint(record):
    os.makedirs("dataset", exist_ok=True)
    new_row = pd.DataFrame([record])
    old_data = load_submitted_data()
    updated = new_row if old_data.empty else pd.concat([old_data, new_row], ignore_index=True)
    updated.to_csv(CSV_FILE, index=False)


def analyze(text):
    scores = cosine_similarity(similarity_model.encode([text]), embeddings)[0]
    best = scores.argmax()
    score = float(scores[best])
    is_similar = score >= SIMILARITY_THRESHOLD
    return {
        "Complaint_ID": uuid.uuid4().hex[:8].upper(),
        "Complaint": text,
        "Department": department_model.predict([text])[0],
        "Urgency": urgency_model.predict([text])[0],
        "Similar_Status": "Similar complaint found" if is_similar else "No similar complaint found",
        "Existing_Complaint": complaints[best] if is_similar else "None",
        "Similarity_Score": round(score, 2),
    }


# ---------- UI helpers ----------
def metric_card(label, value, color=NAVY):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-number" style="color:{color}">{escape(str(value))}</div></div>',
        unsafe_allow_html=True,
    )


def show_result(record):
    urgency = str(record["Urgency"])
    a, b, c = st.columns(3)
    with a:
        metric_card("Department", record["Department"], BLUE)
    with b:
        metric_card("Urgency", urgency, URGENCY_COLORS.get(urgency.lower(), NAVY))
    with c:
        metric_card("Similarity score", record["Similarity_Score"])

    if record["Similar_Status"] == "Similar complaint found":
        st.warning("A similar complaint already exists.")
        st.text(record["Existing_Complaint"])
    else:
        st.success("No similar complaint found.")


# ---------- Header ----------
st.markdown(
    '<div class="top-bar">Citizen Services | Grievance Redressal</div>'
    '<div class="tricolour"></div>'
    '<div class="masthead"><div class="seal">🏛️</div><div>'
    '<div class="title">Public Grievance Redressal Portal</div>'
    '<div class="sub">Petition Triage Engine: AI-based complaint classification</div>'
    '</div></div>',
    unsafe_allow_html=True,
)

# ---------- Login ----------
if "user" not in st.session_state:
    st.subheader("Login")
    with st.form("login_form"):
        username = st.text_input("Username").strip().lower()
        password = st.text_input("Password", type="password")
        login = st.form_submit_button("Login")
    if login:
        account = USERS.get(username)
        if account and account["password"] == password:
            st.session_state.user = username
            st.rerun()
        st.error("Wrong username or password.")
    st.stop()

user = st.session_state.user
role = USERS[user]["role"]

page = st.radio(
    "Menu",
    ROLE_PAGES[role],
    horizontal=True,
    label_visibility="collapsed",
)

info, action = st.columns([5, 1])
info.write(f"Logged in as **{user}** ({role})")
if action.button("Logout"):
    del st.session_state.user
    st.rerun()

# ---------- Dashboard ----------
if page == "Dashboard":
    st.subheader("Dashboard")
    data = load_submitted_data()

    if data.empty:
        st.info("No complaints yet.")
    else:
        levels = data["Urgency"].astype(str).str.lower()
        cards = [
            ("Total complaints", len(data), NAVY),
            ("High urgency", int((levels == "high").sum()), RED),
            ("Medium urgency", int((levels == "medium").sum()), AMBER),
            ("Low urgency", int((levels == "low").sum()), GREEN),
        ]
        for column, card in zip(st.columns(4), cards):
            with column:
                metric_card(*card)

        charts = [("Department", "Complaints by department"), ("Urgency", "Complaints by urgency")]
        for column, (field, title) in zip(st.columns(2), charts):
            with column:
                st.subheader(title)
                counts = data[field].fillna("Unknown").value_counts()
                chart = pd.DataFrame({field: counts.index.astype(str), "Complaints": counts.values})
                st.bar_chart(chart, x=field, y="Complaints", color=BLUE)

        st.subheader("Recent complaints")
        st.dataframe(data.iloc[::-1].head(10), use_container_width=True, hide_index=True)
        if role == "Admin":
            st.download_button(
                "Download records (CSV)",
                data=data.to_csv(index=False).encode("utf-8"),
                file_name="complaint_records.csv",
                mime="text/csv",
            )

# ---------- Submit ----------
elif page == "Submit complaint":
    st.subheader("Submit a complaint")

    with st.form("complaint_form"):
        text = st.text_area(
            "Describe your issue",
            placeholder="Example: A water pipe is leaking near my house...",
            height=150,
        )
        submitted = st.form_submit_button("Submit complaint", use_container_width=True)

    if submitted:
        if not text.strip():
            st.error("Enter your complaint before submitting.")
        else:
            with st.spinner("Analyzing your complaint..."):
                record = analyze(text.strip())
                record["Submitted_By"] = user
                save_complaint(record)
            st.success("Complaint submitted. Save this ID to track it:")
            st.code(record["Complaint_ID"], language=None)
            show_result(record)

# ---------- Track ----------
else:
    st.subheader("Track your complaint")
    search_id = st.text_input("Complaint ID", placeholder="Example: C141BB39")

    if st.button("Search complaint"):
        data = load_submitted_data()
        if role == "Citizen":
            data = data[data["Submitted_By"] == user]
        key = search_id.strip().upper()
        result = data[data["Complaint_ID"].astype(str).str.upper() == key]

        if not key:
            st.warning("Enter your complaint ID.")
        elif result.empty:
            st.error("No complaint found with that ID. Check it and try again.")
        else:
            record = result.iloc[0]
            st.markdown(
                '<div class="info-panel"><b>Complaint description</b><br><br>'
                f'{escape(str(record["Complaint"]))}</div>',
                unsafe_allow_html=True,
            )
            show_result(record)

# ---------- Footer ----------
st.markdown(
    '<div class="site-footer">Petition Triage Engine | Academic project, not an official government website</div>',
    unsafe_allow_html=True,
)