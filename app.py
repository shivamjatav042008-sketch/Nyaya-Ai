import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# =========================================================
# NYAYA AI | Grievance Root-Cause Intelligence
# =========================================================
st.set_page_config(
    page_title="NYAYA AI | Civic Intelligence",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB = "nyaya.db"

CATEGORIES = {
    "Water Supply": ["water", "pipeline", "leak", "pressure", "tap", "supply"],
    "Road & Transport": ["road", "pothole", "traffic", "bridge", "street", "footpath"],
    "Electricity": ["electricity", "power", "light", "wire", "transformer", "outage"],
    "Sanitation": ["garbage", "waste", "dustbin", "drain", "sewage", "cleaning"],
    "Public Safety": ["safety", "danger", "security", "crime", "streetlight", "unsafe"]
}

COLORS = {
    "Water Supply": "#38bdf8",
    "Road & Transport": "#f59e0b",
    "Electricity": "#a78bfa",
    "Sanitation": "#34d399",
    "Public Safety": "#fb7185",
    "Other": "#94a3b8"
}

# ------------------------- DATABASE -------------------------
def database():
    return sqlite3.connect(DB)

def initialize():
    with database() as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT, description TEXT, category TEXT,
            ward TEXT, location TEXT, severity TEXT,
            status TEXT, date TEXT
        )
        """)
        con.execute("""
        CREATE TABLE IF NOT EXISTS actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ward TEXT, category TEXT, recommendation TEXT,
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
        return pd.read_sql_query("SELECT * FROM actions ORDER BY id DESC", con)

def add_complaint(title, description, category, ward, location, severity):
    with database() as con:
        con.execute("""
        INSERT INTO complaints
        (title, description, category, ward, location, severity, status, date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            title, description, category, ward, location,
            severity, "Pending", datetime.now().strftime("%Y-%m-%d %H:%M")
        ))

def load_demo_data():
    samples = [
        ("Low water pressure in morning", "Residents report very low water pressure from the main pipeline every morning.", "Water Supply", "5", "Shanti Nagar", "High"),
        ("Pipeline leakage near market", "Water is leaking continuously from a damaged supply pipeline near the market.", "Water Supply", "5", "Shanti Nagar Market", "High"),
        ("No water supply for two days", "Several homes have not received water from the municipal supply line.", "Water Supply", "5", "Shanti Nagar", "Critical"),
        ("Large pothole on main road", "A deep pothole has formed on the main road and vehicles are swerving around it.", "Road & Transport", "8", "Central Avenue", "High"),
        ("Road surface damaged again", "The road surface is breaking near the bus stop after recent patchwork.", "Road & Transport", "8", "Central Avenue Bus Stop", "Medium"),
        ("Garbage not collected", "Waste has not been collected for several days and bins are overflowing.", "Sanitation", "3", "Lake View Colony", "Medium"),
        ("Overflowing public dustbins", "Public dustbins are full and garbage is scattered around the collection point.", "Sanitation", "3", "Lake View Colony", "High"),
        ("Street lights not working", "Street lights are not functioning on the road near the park after sunset.", "Electricity", "2", "Green Park Road", "Medium"),
        ("Power interruption in locality", "Frequent power interruptions are affecting homes in the locality.", "Electricity", "2", "Green Park Road", "High"),
    ]
    with database() as con:
        count = con.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
        if count:
            return False
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        con.executemany("""
            INSERT INTO complaints
            (title, description, category, ward, location, severity, status, date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [(*s, "Pending", now) for s in samples])
    return True

# ------------------------- ANALYTICS -------------------------
def classify(text):
    text = text.lower()
    scores = {
        category: sum(1 for word in words if re.search(r"\b" + re.escape(word) + r"\b", text))
        for category, words in CATEGORIES.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "Other"

def get_text(row):
    return f"{str(row.get('title', ''))} {str(row.get('description', ''))}".strip()

def similar_complaints(df, selected_id):
    if len(df) < 2:
        return pd.DataFrame()
    selected_rows = df[df.id == selected_id]
    if selected_rows.empty:
        return pd.DataFrame()
    docs = (df.title.fillna("") + " " + df.description.fillna("")).tolist()
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(docs)
        idx = df.index.get_loc(selected_rows.index[0])
        scores = cosine_similarity(matrix[idx:idx+1], matrix).flatten()
    except ValueError:
        return pd.DataFrame()
    result = df.copy()
    result["Similarity"] = (scores * 100).round(1)
    return result[result.id != selected_id].sort_values("Similarity", ascending=False)

def root_analysis(df):
    results = []
    if df.empty:
        return pd.DataFrame()
    for (ward, category), group in df.groupby(["ward", "category"]):
        if len(group) < 2:
            continue
        docs = (group.title.fillna("") + " " + group.description.fillna("")).tolist()
        try:
            matrix = TfidfVectorizer(stop_words="english").fit_transform(docs)
            sim = cosine_similarity(matrix)
            n = len(docs)
            similarity = (sim.sum() - n) / (n * (n - 1))
        except ValueError:
            similarity = 0
        score = min(100, len(group) * 10 + similarity * 50)
        results.append({
            "Ward": str(ward), "Category": category,
            "Complaints": len(group),
            "Similarity": round(similarity * 100, 1),
            "Pattern Score": round(score, 1)
        })
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values("Pattern Score", ascending=False)

def recommend(category):
    recommendations = {
        "Water Supply": "Inspect the supply network, measure pressure at multiple points, and verify suspected leaks before repair.",
        "Road & Transport": "Conduct a site inspection, document road damage, and prioritize repairs based on risk and traffic impact.",
        "Electricity": "Arrange an electrical infrastructure inspection and verify the source of repeated interruptions.",
        "Sanitation": "Review collection frequency, inspect overflow points, and coordinate a cleanup with the responsible team.",
        "Public Safety": "Arrange a site-level safety assessment and refer verified risks to the responsible authority.",
        "Other": "Route the complaint for manual review and assign it to the relevant department."
    }
    return recommendations.get(category, recommendations["Other"])

initialize()
df = get_complaints()
roots = root_analysis(df)

# ------------------------- PREMIUM VISUAL DESIGN -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#07111f; --panel:#101e31; --line:#24364d; --muted:#9fb0c5; --white:#eef5ff; --blue:#60a5fa; }
.stApp { background: radial-gradient(ellipse at 10% 0%, #142b48 0%, #07111f 42%); color:var(--white); font-family:'DM Sans',sans-serif; }
[data-testid="stHeader"] { background:rgba(7,17,31,.82); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0d1b2d,#091321); border-right:1px solid #24364d; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#edf5ff !important; letter-spacing:-.4px; }
p, label, .stMarkdown { color:#d4deeb; }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1500px; }
.hero { padding:28px 30px; border:1px solid #29425f; border-radius:20px; background:linear-gradient(115deg,rgba(24,55,88,.95),rgba(13,29,49,.92)); margin-bottom:22px; box-shadow:0 18px 50px rgba(0,0,0,.18); }
.eyebrow { color:#7dd3fc; font-size:11px; font-weight:700; letter-spacing:2px; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk',sans-serif; color:#f4f8ff; font-size:34px; font-weight:700; margin:7px 0 4px; }
.hero-sub { color:#b8c8dc; font-size:14px; }
.metric { background:linear-gradient(145deg,#14263d,#0e1b2d); border:1px solid #2a405a; border-radius:16px; padding:18px 20px; min-height:115px; box-shadow:0 10px 28px rgba(0,0,0,.12); }
.metric-label { color:#9fb3ca; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.8px; }
.metric-value { color:#f3f8ff; font-family:'Space Grotesk',sans-serif; font-size:32px; font-weight:700; margin-top:7px; }
.metric-foot { color:#7dd3fc; font-size:11px; margin-top:2px; }
.section-kicker { color:#7dd3fc; text-transform:uppercase; letter-spacing:1.5px; font-size:11px; font-weight:700; margin-bottom:4px; }
div[data-testid="stMetric"] { background:#112238; border:1px solid #2a405a; padding:14px 16px; border-radius:13px; }
div[data-testid="stMetric"] label { color:#a9bad0 !important; }
.stButton>button, .stFormSubmitButton>button { border-radius:10px; border:1px solid #3b82f6; background:linear-gradient(90deg,#2563eb,#0ea5e9); color:white; font-weight:700; min-height:42px; }
.stButton>button:hover, .stFormSubmitButton>button:hover { border-color:#7dd3fc; color:white; filter:brightness(1.08); }
div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea, div[data-baseweb="select"] > div { background:#0e1c2e; color:#edf5ff; border-color:#314761; border-radius:9px; }
div[data-testid="stExpander"] { border:1px solid #2b4058; border-radius:12px; background:#0e1d30; }
hr { border-color:#263b53; }
.small-note { color:#8fa4bc; font-size:12px; }
</style>
""", unsafe_allow_html=True)

# ------------------------- SIDEBAR -------------------------
st.sidebar.markdown("## 🏛️ NYAYA AI")
st.sidebar.caption("CIVIC INTELLIGENCE PLATFORM")
st.sidebar.divider()
pages = [
    "Command Center", "Submit Complaint", "AI Complaint Analyzer",
    "Root Cause Intelligence", "Prevention Center"
]
page = st.sidebar.radio("NAVIGATION", pages, label_visibility="visible")
st.sidebar.divider()
st.sidebar.markdown("**SYSTEM STATUS**")
st.sidebar.success("Prototype online")
st.sidebar.caption("Detect patterns. Investigate causes. Prevent recurrence.")
st.sidebar.divider()
st.sidebar.markdown("<span class='small-note'>NYAYA AI • HACKATHON EDITION</span>", unsafe_allow_html=True)

# ------------------------- HEADER HELPERS -------------------------
def hero(kicker, title, subtitle):
    st.markdown(
        f"""<div class="hero"><div class="eyebrow">{kicker}</div>
        <div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div></div>""",
        unsafe_allow_html=True
    )

def metric_card(col, label, value, foot):
    col.markdown(
        f"""<div class="metric"><div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>""",
        unsafe_allow_html=True
    )

# ------------------------- COMMAND CENTER -------------------------
if page == "Command Center":
    total = len(df)
    pending = int((df.status == "Pending").sum()) if total else 0
    resolved = int((df.status == "Resolved").sum()) if total else 0
    critical = int((df.severity == "Critical").sum()) if total else 0
    hero("NYAYA AI / CIVIC OPERATIONS", "Grievance Intelligence Command Center",
         "A unified view of citizen complaints, recurring patterns and preventive action.")
    a,b,c,d = st.columns(4)
    metric_card(a, "Total complaints", total, "All registered records")
    metric_card(b, "Awaiting action", pending, "Currently pending")
    metric_card(c, "Resolved", resolved, "Marked as resolved")
    metric_card(d, "Critical priority", critical, "Requires urgent review")
    st.write("")
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("<div class='section-kicker'>01 / Service distribution</div>", unsafe_allow_html=True)
        st.subheader("Complaints by category")
        if total:
            chart = df.category.value_counts().rename_axis("Category").reset_index(name="Complaints")
            fig = px.pie(chart, names="Category", values="Complaints", hole=.68,
                         color="Category", color_discrete_map=COLORS)
            fig.update_traces(textposition="inside", textinfo="percent")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce8f7", legend_title="", margin=dict(t=10,b=10,l=5,r=5),
                annotations=[dict(text=str(total), x=.5, y=.5, font_size=25, showarrow=False, font_color="#f4f8ff")]
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No complaint records yet. Add a sample dataset to preview the dashboard.")
    with right:
        st.markdown("<div class='section-kicker'>02 / Geographic distribution</div>", unsafe_allow_html=True)
        st.subheader("Ward-wise complaint load")
        if total:
            ward_data = df.ward.value_counts().rename_axis("Ward").reset_index(name="Complaints")
            fig = px.bar(ward_data, x="Ward", y="Complaints", text="Complaints",
                         color="Complaints", color_continuous_scale=["#164e63","#0ea5e9","#93c5fd"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#dce8f7", coloraxis_showscale=False,
                              margin=dict(t=15,b=10,l=5,r=5), xaxis_title="Ward", yaxis_title="Records")
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(gridcolor="#24364d")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Ward analytics will appear after complaints are submitted.")
    st.markdown("<div class='section-kicker'>03 / Priority monitoring</div>", unsafe_allow_html=True)
    x,y = st.columns(2)
    with x:
        st.subheader("Severity overview")
        if total:
            sev = df.severity.value_counts().reindex(["Critical","High","Medium","Low"], fill_value=0).reset_index()
            sev.columns = ["Severity","Count"]
            fig = px.bar(sev, x="Count", y="Severity", orientation="h", text="Count",
                         color="Severity", color_discrete_map={"Critical":"#fb7185","High":"#f59e0b","Medium":"#38bdf8","Low":"#34d399"})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#dce8f7",
                              showlegend=False,margin=dict(t=5,b=5,l=5,r=5))
            fig.update_xaxes(showgrid=True,gridcolor="#24364d")
            fig.update_yaxes(title="")
            st.plotly_chart(fig,use_container_width=True)
        else:
            st.caption("Severity distribution will appear here.")
    with y:
        st.subheader("Recurring pattern signals")
        if not roots.empty:
            st.dataframe(roots.rename(columns={"Pattern Score":"Signal Score"}), use_container_width=True, hide_index=True)
        else:
            st.info("No repeated ward/category patterns detected yet.")
    st.markdown("<div class='section-kicker'>04 / Latest records</div>", unsafe_allow_html=True)
    st.subheader("Recent complaints")
    if total:
        st.dataframe(df[["id","title","category","ward","severity","status","date"]].head(8),
                     use_container_width=True, hide_index=True)
    else:
        st.info("The command center is ready. Submit a complaint or load demo data to populate it.")
    with st.expander("Hackathon demo data"):
        st.write("Load nine fictional complaints across multiple wards to demonstrate pattern detection. This does not use real citizen data.")
        if st.button("Load demo dataset", key="load_demo"):
            if load_demo_data():
                st.success("Demo dataset loaded.")
                st.rerun()
            else:
                st.warning("The database already contains records. Demo data was not added again.")

# ------------------------- SUBMIT COMPLAINT -------------------------
elif page == "Submit Complaint":
    hero("CITIZEN SERVICE INTAKE", "Register a grievance", "Capture a clear complaint so the system can classify it and compare it with previous reports.")
    with st.container(border=True):
        with st.form("complaint_form", clear_on_submit=True):
            title = st.text_input("Complaint title", placeholder="Example: Repeated water supply interruption")
            description = st.text_area("Describe the issue", placeholder="Explain what is happening, how often it occurs, and the affected area...", height=130)
            c1,c2,c3 = st.columns(3)
            ward = c1.text_input("Ward number", placeholder="e.g. 5")
            location = c2.text_input("Locality / landmark", placeholder="e.g. Shanti Nagar")
            severity = c3.selectbox("Priority level", ["Low","Medium","High","Critical"], index=1)
            submitted = st.form_submit_button("✦  Analyze and register complaint", use_container_width=True)
            if submitted:
                if not all([title.strip(), description.strip(), ward.strip(), location.strip()]):
                    st.error("Please complete all fields before submitting.")
                else:
                    category = classify(title + " " + description)
                    add_complaint(title.strip(), description.strip(), category, ward.strip(), location.strip(), severity)
                    st.success("Complaint registered successfully.")
                    st.info(f"Initial category match: **{category}**. This is a keyword-based classification and can be reviewed by an operator.")
                    st.rerun()
    st.caption("Privacy note: use fictional/sample information for demonstrations. Do not enter sensitive personal details.")

# ------------------------- AI COMPLAINT ANALYZER -------------------------
elif page == "AI Complaint Analyzer":
    hero("TEXT INTELLIGENCE", "Complaint similarity analyzer", "Compare a selected report with the complaint history using TF-IDF text vectors and cosine similarity.")
    if df.empty:
        st.warning("No complaints available. Load demo data from the Command Center or submit a complaint.")
    else:
        selected = st.selectbox("Select a complaint", df.id.tolist(),
            format_func=lambda x: f"#{x} · {df[df.id == x].iloc[0].title}")
        row = df[df.id == selected].iloc[0]
        a,b,c = st.columns(3)
        a.metric("Detected category", row.category)
        b.metric("Ward", row.ward)
        c.metric("Priority", row.severity)
        st.markdown("#### Selected complaint")
        st.info(f"**{row.title}**\n\n{row.description}")
        similar = similar_complaints(df, selected)
        st.markdown("#### Closest text matches")
        if similar.empty:
            st.info("Not enough text variation or records to calculate useful matches.")
        else:
            top = similar.head(8)
            fig = px.bar(top.sort_values("Similarity"), x="Similarity", y="title", orientation="h",
                         color="Similarity", color_continuous_scale=["#164e63","#0ea5e9","#93c5fd"],
                         hover_data=["id","category","ward"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#dce8f7",coloraxis_showscale=False,
                              xaxis_title="Text similarity (%)",yaxis_title="",margin=dict(t=10,b=10,l=5,r=5))
            st.plotly_chart(fig,use_container_width=True)
            st.dataframe(top[["id","title","category","ward","severity","Similarity"]],use_container_width=True,hide_index=True)
        st.caption("Similarity is a text-based comparison, not proof that two complaints have the same real-world cause.")

# ------------------------- ROOT CAUSE INTELLIGENCE -------------------------
elif page == "Root Cause Intelligence":
    hero("PATTERN DISCOVERY", "Root-cause intelligence", "Surface repeated complaint clusters by ward and service category for human investigation.")
    if roots.empty:
        st.info("No recurring patterns detected yet. Add at least two complaints in the same ward and category, or load demo data.")
    else:
        st.markdown("#### Highest-priority pattern signals")
        for _, r in roots.iterrows():
            with st.container(border=True):
                c1,c2,c3 = st.columns([1.2,1,1])
                c1.markdown(f"**{r['Category']}**  \nWard {r['Ward']}")
                c2.metric("Related complaints", int(r["Complaints"]))
                c3.metric("Pattern score", f"{r['Pattern Score']}/100")
                st.progress(min(1.0, float(r["Pattern Score"])/100))
                st.write(f"Average text similarity within this group: **{r['Similarity']}%**")
                st.warning("Potential recurring issue detected. This is a statistical pattern hypothesis, not a verified root cause.")
                st.write("**Suggested investigation:**", recommend(r["Category"]))
    st.caption("Pattern score combines group size and average text similarity. It is a prioritization signal, not a probability or causal finding.")

# ------------------------- PREVENTION CENTER -------------------------
elif page == "Prevention Center":
    hero("PREVENTIVE GOVERNANCE", "Prevention action center", "Turn recurring signals into trackable inspection and prevention tasks.")
    if roots.empty:
        st.info("No recurring patterns to act on yet. Add complaint records first.")
    else:
        for _, r in roots.iterrows():
            with st.container(border=True):
                left,right = st.columns([3,1])
                with left:
                    st.markdown(f"**{r['Category']} · Ward {r['Ward']}**")
                    st.write(f"{int(r['Complaints'])} related complaints · Pattern score {r['Pattern Score']}/100")
                    st.write(recommend(r["Category"]))
                with right:
                    if st.button("＋ Create action", key=f"create_{r['Ward']}_{r['Category']}", use_container_width=True):
                        with database() as con:
                            con.execute("""INSERT INTO actions (ward,category,recommendation,status)
                                           VALUES (?,?,?,?)""",
                                         (r["Ward"],r["Category"],recommend(r["Category"]),"Planned"))
                        st.success("Action created.")
                        st.rerun()
    st.markdown("#### Action tracking register")
    actions = get_actions()
    if actions.empty:
        st.caption("No preventive actions have been created yet.")
    else:
        statuses = ["Planned","Inspection Scheduled","In Progress","Verified Complete"]
        for _, action in actions.iterrows():
            with st.container(border=True):
                a,b = st.columns([2,1])
                a.markdown(f"**{action['category']} · Ward {action['ward']}**")
                a.write(action["recommendation"])
                current = action["status"] if action["status"] in statuses else "Planned"
                new_status = b.selectbox("Action status",statuses,index=statuses.index(current),key=f"status_{action['id']}")
                if b.button("Update status",key=f"update_{action['id']}",use_container_width=True):
                    with database() as con:
                        con.execute("UPDATE actions SET status=? WHERE id=?",(new_status,action["id"]))
                    st.success("Action status updated.")
                    st.rerun()

st.sidebar.divider()
st.sidebar.caption(f"Records in workspace: {len(df)}")
st.sidebar.caption("NYAYA AI • Prototype build")
