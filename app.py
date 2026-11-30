
import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================
# NYAYA AI CONFIGURATION
# ==============================

st.set_page_config(
    page_title="NYAYA AI",
    page_icon="🏛️",
    layout="wide"
)

DB = "nyaya.db"

CATEGORIES = {
    "Water Supply": ["water", "pipeline", "leak", "pressure", "tap"],
    "Road & Transport": ["road", "pothole", "traffic", "bridge"],
    "Electricity": ["electricity", "power", "light", "wire"],
    "Sanitation": ["garbage", "waste", "dustbin", "drain"],
    "Public Safety": ["safety", "danger", "security", "crime"]
}

# ==============================
# DATABASE
# ==============================

def database():
    return sqlite3.connect(DB)

def initialize():
    with database() as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            description TEXT,
            category TEXT,
            ward TEXT,
            location TEXT,
            severity TEXT,
            status TEXT,
            date TEXT
        )
        """)

        con.execute("""
        CREATE TABLE IF NOT EXISTS actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ward TEXT,
            category TEXT,
            recommendation TEXT,
            status TEXT
        )
        """)

def get_complaints():
    with database() as con:
        return pd.read_sql_query(
            "SELECT * FROM complaints ORDER BY id DESC", con
        )

def get_actions():
    with database() as con:
        return pd.read_sql_query("SELECT * FROM actions", con)

def add_complaint(title, description, category,
                  ward, location, severity):
    with database() as con:
        con.execute("""
        INSERT INTO complaints
        (title, description, category, ward, location,
         severity, status, date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            title, description, category,
            ward, location, severity, "Pending",
            datetime.now().strftime("%Y-%m-%d %H:%M")
        ))

# ==============================
# AI CLASSIFICATION
# ==============================

def classify(text):
    text = text.lower()
    scores = {}

    for category, words in CATEGORIES.items():
        scores[category] = sum(
            1 for word in words if word in text
        )

    best = max(scores, key=scores.get)

    return best if scores[best] > 0 else "Other"

# ==============================
# SIMILARITY ANALYSIS
# ==============================

def similar_complaints(df, selected_id):
    selected = df[df.id == selected_id].iloc[0]

    if len(df) < 2:
        return pd.DataFrame()

    documents = (
        df.title.fillna("") + " " +
        df.description.fillna("")
    ).tolist()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(documents)

    index = df.index.get_loc(selected.name)

    scores = cosine_similarity(
        matrix[index:index+1], matrix
    ).flatten()

    result = df.copy()
    result["Similarity"] = (scores * 100).round(1)

    result = result[result.id != selected_id]

    return result.sort_values(
        "Similarity", ascending=False
    )

# ==============================
# ROOT CAUSE ANALYSIS
# ==============================

def root_analysis(df):

    results = []

    if df.empty:
        return pd.DataFrame()

    groups = df.groupby(["ward", "category"])

    for (ward, category), group in groups:

        if len(group) < 2:
            continue

        texts = (
            group.title.fillna("") + " " +
            group.description.fillna("")
        ).tolist()

        try:
            vectorizer = TfidfVectorizer(
                stop_words="english"
            )
            matrix = vectorizer.fit_transform(texts)

            similarities = cosine_similarity(matrix)

            n = len(texts)
            similarity = (
                similarities.sum() - n
            ) / (n * (n - 1))

        except ValueError:
            similarity = 0

        score = min(
            100,
            len(group) * 10 + similarity * 50
        )

        results.append({
            "Ward": ward,
            "Category": category,
            "Complaints": len(group),
            "Similarity": round(similarity * 100, 1),
            "Pattern Score": round(score, 1)
        })

    return pd.DataFrame(results).sort_values(
        "Pattern Score", ascending=False
    ) if results else pd.DataFrame()

# ==============================
# RECOMMENDATIONS
# ==============================

def recommend(category):

    recommendations = {
        "Water Supply":
        "Inspect water pipelines, check pressure and repair verified leaks.",

        "Road & Transport":
        "Inspect damaged roads and arrange necessary repairs.",

        "Electricity":
        "Inspect electrical infrastructure and identify faults.",

        "Sanitation":
        "Improve garbage collection and inspect waste disposal areas.",

        "Public Safety":
        "Conduct a safety inspection and coordinate with authorities.",

        "Other":
        "Send the complaint for manual investigation."
    }

    return recommendations.get(category, recommendations["Other"])

initialize()

# ==============================
# DESIGN
# ==============================

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #111d32;
}
h1, h2, h3 {
    color: #60a5fa !important;
}
.metric-card {
    background: #17263d;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #293b55;
}
.metric-number {
    font-size: 30px;
    font-weight: bold;
    color: #60a5fa;
}
.metric-title {
    color: #cbd5e1;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# SIDEBAR
# ==============================

st.sidebar.title("🏛️ NYAYA AI")
st.sidebar.caption("Intelligent Grievance Prevention")
st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Submit Complaint",
        "AI Complaint Analyzer",
        "Root Cause Intelligence",
        "Prevention Center"
    ]
)

st.sidebar.divider()
st.sidebar.info("Fix the cause. Prevent recurrence.")

df = get_complaints()

# ==============================
# DASHBOARD
# ==============================

if page == "Dashboard":

    st.title("🏛️ Command Center")
    st.caption("AI-powered grievance intelligence dashboard")

    total = len(df)

    pending = (
        len(df[df.status == "Pending"]) if total else 0
    )

    resolved = (
        len(df[df.status == "Resolved"]) if total else 0
    )

    patterns = root_analysis(df)

    recurring = len(patterns)

    a, b, c, d = st.columns(4)

    metrics = [
        (a, "Total Complaints", total),
        (b, "Pending Complaints", pending),
        (c, "Resolved", resolved),
        (d, "Recurring Patterns", recurring)
    ]

    for col, label, value in metrics:
        col.markdown(
            f"""
            <div class="metric-card">
            <div class="metric-title">{label}</div>
            <div class="metric-number">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Complaints by Category")

        if total:
            chart = df.category.value_counts().reset_index()
            chart.columns = ["Category", "Count"]

            fig = px.pie(
                chart,
                names="Category",
                values="Count",
                hole=0.5
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Submit complaints to see analytics.")

    with right:
        st.subheader("Ward-wise Complaints")

        if total:
            chart = df.ward.value_counts().reset_index()
            chart.columns = ["Ward", "Count"]

            fig = px.bar(
                chart,
                x="Ward",
                y="Count",
                color="Count"
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data available.")

    st.subheader("Recent Complaints")

    if total:
        st.dataframe(
            df[["id", "title", "category", "ward",
                "severity", "status"]],
            use_container_width=True,
            hide_index=True
        )

# ==============================
# SUBMIT COMPLAINT
# ==============================

elif page == "Submit Complaint":

    st.title("📝 Citizen Complaint Portal")

    with st.form("complaint"):

        title = st.text_input("Complaint Title")

        description = st.text_area(
            "Describe your problem"
        )

        c1, c2 = st.columns(2)

        with c1:
            ward = st.text_input("Ward Number")

            location = st.text_input("Location")

        with c2:
            severity = st.selectbox(
                "Severity",
                ["Low", "Medium", "High", "Critical"]
            )

        submit = st.form_submit_button(
            "Analyze & Submit Complaint",
            use_container_width=True
        )

        if submit:

            if not all([
                title.strip(),
                description.strip(),
                ward.strip(),
                location.strip()
            ]):
                st.error("Please fill all fields.")

            else:
                category = classify(title + " " + description)

                add_complaint(
                    title, description, category,
                    ward, location, severity
                )

                st.success("Complaint registered successfully!")
                st.info(f"AI detected category: {category}")

                st.rerun()

# ==============================
# AI ANALYZER
# ==============================

elif page == "AI Complaint Analyzer":

    st.title("🧠 AI Complaint Analyzer")

    if df.empty:
        st.warning("Please submit complaints first.")

    else:
        selected = st.selectbox(
            "Choose a complaint",
            df.id.tolist(),
            format_func=lambda x:
            f"#{x} - {df[df.id == x].iloc[0].title}"
        )

        row = df[df.id == selected].iloc[0]

        st.info(
            f"Category: {row.category} | Ward: {row.ward}"
        )

        similar = similar_complaints(df, selected)

        st.subheader("Similar Complaints")

        if similar.empty:
            st.info("No similar complaints found.")

        else:
            st.dataframe(
                similar[[
                    "id", "title", "category",
                    "ward", "Similarity"
                ]].head(10),
                use_container_width=True,
                hide_index=True
            )

# ==============================
# ROOT CAUSE INTELLIGENCE
# ==============================

elif page == "Root Cause Intelligence":

    st.title("🔍 Root Cause Intelligence")

    st.caption(
        "Discover recurring patterns and potential common causes."
    )

    roots = root_analysis(df)

    if roots.empty:
        st.info(
            "No recurring patterns detected. "
            "Add more complaints or load demo data."
        )

    else:

        for _, row in roots.iterrows():

            with st.expander(
                f"⚠️ {row['Category']} | {row['Ward']}"
                f" | {row['Complaints']} complaints",
                expanded=True
            ):

                a, b, c = st.columns(3)

                a.metric("Complaints", row["Complaints"])
                b.metric("Text Similarity", f"{row['Similarity']}%")
                c.metric("Pattern Score", f"{row['Pattern Score']}/100")

                st.warning(
                    "Possible common underlying issue. "
                    "This is a pattern hypothesis, not proven causation."
                )

                st.write(
                    "**Recommended Action:**",
                    recommend(row["Category"])
                )

# ==============================
# PREVENTION CENTER
# ==============================

elif page == "Prevention Center":

    st.title("🛡️ Prevention Action Center")

    roots = root_analysis(df)

    st.subheader("Preventive Recommendations")

    if roots.empty:
        st.info("No recurring patterns to act on yet.")

    else:

        for _, row in roots.iterrows():

            with st.container(border=True):

                st.write(
                    f"**{row['Category']} - {row['Ward']}**"
                )

                st.write(
                    f"{row['Complaints']} related complaints"
                )

                action = recommend(row["Category"])

                st.write(action)

                if st.button(
                    "Create Preventive Action",
                    key=f"{row['Ward']}_{row['Category']}"
                ):

                    with database() as con:
                        con.execute("""
                        INSERT INTO actions
                        (ward, category, recommendation, status)
                        VALUES (?, ?, ?, ?)
                        """, (
                            row["Ward"], row["Category"],
                            action, "Planned"
                        ))

                    st.success("Action created!")
                    st.rerun()

    st.divider()

    st.subheader("Track Preventive Actions")

    actions = get_actions()

    if actions.empty:
        st.info("No actions created yet.")

    else:

        for _, action in actions.iterrows():

            with st.container(border=True):

                st.write(
                    f"**{action['category']} - {action['ward']}**"
                )

                st.write(action["recommendation"])

                statuses = [
                    "Planned",
                    "Inspection Scheduled",
                    "In Progress",
                    "Verified Complete"
                ]

                current = (
                    action["status"]
                    if action["status"] in statuses
                    else "Planned"
                )

                status = st.selectbox(
                    "Action status",
                    statuses,
                    index=statuses.index(current),
                    key=f"status_{action['id']}"
                )

                if st.button(
                    "Update Status",
                    key=f"update_{action['id']}"
                ):

                    with database() as con:
                        con.execute(
                            "UPDATE actions SET status=? WHERE id=?",
                            (status, action["id"])
                        )

                    st.success("Status updated!")
                    st.rerun()

st.sidebar.divider()
st.sidebar.caption("NYAYA AI | Hackathon Edition")
