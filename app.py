import re
import sqlite3
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="NYAYA AI | Civic Intelligence", page_icon="🏛️", layout="wide")
DB = "nyaya.db"

from nyaya_core import classify, clean, validate_complaint


# ---- SECURITY: staff authentication (credentials live in Streamlit Secrets) ----
import hashlib
import hmac
import secrets as crypto_secrets

PBKDF2_ITERATIONS = 310_000

def verify_staff_password(username: str, password: str):
    """Verify PBKDF2 password hashes stored in Streamlit Secrets."""
    try:
        user = st.secrets["auth"]["users"].get(username)
        if not user:
            # Perform a dummy hash to reduce username-enumeration timing differences.
            hashlib.pbkdf2_hmac("sha256", password.encode(), b"nyaya-dummy-salt", PBKDF2_ITERATIONS)
            return None
        salt = bytes.fromhex(str(user["salt"]))
        expected = str(user["password_hash"])
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS).hex()
        if hmac.compare_digest(actual, expected):
            role = str(user.get("role", "viewer")).lower()
            return role if role in {"admin", "officer", "viewer"} else None
    except (KeyError, TypeError, ValueError):
        return None
    return None

def require_staff_login():
    """Gate all complaint records and staff tools behind an authenticated session."""
    if st.session_state.get("nyaya_authenticated") is True:
        with st.sidebar:
            st.success(f"Signed in as: {st.session_state.get('nyaya_username', 'staff')} ({st.session_state.get('nyaya_role', 'viewer')})")
            if st.button("Log out / लॉग आउट", use_container_width=True):
                for key in ("nyaya_authenticated", "nyaya_username", "nyaya_role", "login_attempts"):
                    st.session_state.pop(key, None)
                st.rerun()
        return True

    st.title("🏛️ NYAYA AI — Staff sign in")
    st.info("This prototype now requires staff sign-in. Credentials are stored in Streamlit Secrets, not in the source code.")
    with st.form("staff_login"):
        username = st.text_input("Username", max_chars=60)
        password = st.text_input("Password", type="password", max_chars=256)
        submitted = st.form_submit_button("Sign in", use_container_width=True)
    if submitted:
        attempts = int(st.session_state.get("login_attempts", 0))
        if attempts >= 8:
            st.error("Too many attempts in this session. Reload later or ask the app administrator.")
            return False
        role = verify_staff_password(username.strip(), password)
        if role:
            st.session_state["nyaya_authenticated"] = True
            st.session_state["nyaya_username"] = username.strip()
            st.session_state["nyaya_role"] = role
            st.session_state["login_attempts"] = 0
            st.rerun()
        else:
            st.session_state["login_attempts"] = attempts + 1
            st.error("Sign-in failed. Check your username and password.")
    st.caption("Do not use real citizen data in this prototype. Session-only attempt limits are not a substitute for production rate limiting.")
    return False

if not require_staff_login():
    st.stop()

COLORS = {"Water Supply":"#38BDF8","Road & Transport":"#F59E0B","Electricity":"#A78BFA",
          "Sanitation":"#34D399","Public Safety":"#FB7185","Other":"#94A3B8"}

def connect():
    # SQLite connections are short-lived; WAL improves concurrent read/write behaviour.
    con = sqlite3.connect(DB, timeout=20)
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=20000")
    return con

def initialize():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, description TEXT, category TEXT,
            ward TEXT, location TEXT, severity TEXT, status TEXT, date TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ward TEXT, category TEXT,
            recommendation TEXT, status TEXT)""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_complaints_ward_category ON complaints(ward, category)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_actions_status ON actions(status)")
        con.execute("PRAGMA journal_mode=WAL")

def get_complaints():
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM complaints ORDER BY id DESC", con)

def get_actions():
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM actions ORDER BY id DESC", con)

def add_complaint(title, description, category, ward, location, severity):
    errors = validate_complaint(title, description, ward, location)
    if errors:
        raise ValueError(" ".join(errors))
    allowed_categories = {"Water Supply", "Road & Transport", "Electricity", "Sanitation", "Public Safety", "Other"}
    allowed_severities = {"Low", "Medium", "High", "Critical"}
    if category not in allowed_categories or severity not in allowed_severities:
        raise ValueError("Invalid category or priority.")
    with connect() as con:
        con.execute("""INSERT INTO complaints
            (title,description,category,ward,location,severity,status,date)
            VALUES (?,?,?,?,?,?,?,?)""",
            (title,description,category,ward,location,severity,"Pending",datetime.now().strftime("%Y-%m-%d %H:%M")))

def demo_data():
    rows = [
        ("Low water pressure in morning","Very low water pressure from the main pipeline every morning.","Water Supply","5","Shanti Nagar","High"),
        ("Pipeline leakage near market","Water leaks continuously from a damaged supply pipeline.","Water Supply","5","Shanti Nagar","High"),
        ("No water supply for two days","Homes have not received water from the municipal supply line.","Water Supply","5","Shanti Nagar","Critical"),
        ("Large pothole on main road","A deep pothole has formed on the main road.","Road & Transport","8","Central Avenue","High"),
        ("Road surface damaged again","Road surface is breaking near the bus stop.","Road & Transport","8","Central Avenue","Medium"),
        ("Garbage not collected","Waste has not been collected and bins are overflowing.","Sanitation","3","Lake View Colony","Medium"),
        ("Overflowing public dustbins","Dustbins are full and garbage is scattered around.","Sanitation","3","Lake View Colony","High"),
        ("Street lights not working","Street lights are not functioning after sunset.","Electricity","2","Green Park Road","Medium"),
        ("Power interruption in locality","Frequent power interruptions affect homes.","Electricity","2","Green Park Road","High"),
    ]
    with connect() as con:
        if con.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]:
            return False
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        con.executemany("""INSERT INTO complaints
            (title,description,category,ward,location,severity,status,date)
            VALUES (?,?,?,?,?,?,?,?)""", [(*r,"Pending",now) for r in rows])
    return True

def similarity(frame, selected_id):
    if len(frame) < 2: return pd.DataFrame()
    selected = frame[frame.id == selected_id]
    if selected.empty: return pd.DataFrame()
    docs = (frame.title.fillna("")+" "+frame.description.fillna("")).tolist()
    try:
        matrix = TfidfVectorizer(stop_words="english",ngram_range=(1,2),sublinear_tf=True).fit_transform(docs)
        idx = frame.index.get_loc(selected.index[0])
        values = cosine_similarity(matrix[idx:idx+1],matrix).flatten()
    except ValueError:
        return pd.DataFrame()
    out = frame.copy()
    out["Similarity"] = (values*100).round(1)
    return out[(out.id != selected_id)&(out.Similarity >= 12)].sort_values("Similarity",ascending=False)

def patterns(frame):
    if frame.empty: return pd.DataFrame()
    work = frame.copy()
    work["ward_key"] = work.ward.fillna("").astype(str).str.strip().str.lower()
    work["loc_key"] = work.location.fillna("").astype(str).apply(clean)
    rows = []
    for (ward,cat,loc),g in work.groupby(["ward_key","category","loc_key"]):
        if len(g)<2: continue
        docs=(g.title.fillna("")+" "+g.description.fillna("")).tolist()
        try:
            mat=TfidfVectorizer(stop_words="english",ngram_range=(1,2)).fit_transform(docs)
            sim=cosine_similarity(mat)
            n=len(docs); avg=float((sim.sum()-n)/(n*(n-1)))
        except ValueError: avg=0.0
        sev={"Low":1,"Medium":2,"High":3,"Critical":4}
        score=min(100, min(len(g)/5,1)*45 + avg*35 + g.severity.map(sev).fillna(1).mean()/4*20)
        rows.append({"Ward":str(g.ward.iloc[0]),"Category":cat,"Locality":g.location.iloc[0],
                     "Reports":len(g),"Similarity":round(avg*100,1),"Signal Score":round(score,1),
                     "High/Critical":int(g.severity.isin(["High","Critical"]).sum())})
    return pd.DataFrame(rows).sort_values("Signal Score",ascending=False) if rows else pd.DataFrame()

def advice(category):
    return {
        "Water Supply":"Inspect the distribution line, measure pressure at nearby points and verify leaks.",
        "Road & Transport":"Inspect the damaged stretch and prioritize repair based on public risk and traffic.",
        "Electricity":"Refer to the authorized electricity team for a safe infrastructure inspection.",
        "Sanitation":"Check collection schedules, inspect overflow points and coordinate cleanup.",
        "Public Safety":"Arrange a site safety assessment and refer verified hazards to the responsible authority.",
        "Other":"Route the report for manual review and assign the relevant department."
    }.get(category,"Route for manual review.")

initialize()
df=get_complaints()
root=patterns(df)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp{background:radial-gradient(ellipse at 12% 0%,#17395a 0%,#07111f 46%);color:#edf5ff;font-family:'DM Sans',sans-serif}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#10243a,#081321);border-right:1px solid #29415d}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:#f2f7ff!important}
.block-container{padding-top:1.8rem;max-width:1500px}
.hero{padding:28px 30px;border:1px solid #34516f;border-radius:20px;background:linear-gradient(115deg,#193e63,#0c1d31);margin-bottom:22px}
.eyebrow{color:#67e8f9;font-size:11px;font-weight:700;letter-spacing:2px}
.hero-title{font-family:'Space Grotesk';font-size:clamp(25px,3vw,36px);font-weight:700;margin:7px 0}
.hero-sub{color:#bfd0e3;font-size:14px}
.kpi{background:linear-gradient(145deg,#142b45,#0d1c2e);border:1px solid #2d4764;border-radius:16px;padding:18px;min-height:112px}
.kpi-label{color:#a9bed5;font-size:12px;font-weight:700;text-transform:uppercase}
.kpi-value{font-family:'Space Grotesk';font-size:32px;font-weight:700;margin-top:7px;color:#f3f8ff}
.kpi-foot{color:#67e8f9;font-size:11px}
.kicker{color:#67e8f9;text-transform:uppercase;letter-spacing:1.5px;font-size:11px;font-weight:700;margin-top:12px}

.command-hero{display:grid;grid-template-columns:1.65fr 1fr;gap:18px;padding:30px;border:1px solid #365b7b;border-radius:22px;background:linear-gradient(118deg,rgba(22,64,99,.98),rgba(9,26,44,.98));box-shadow:0 18px 45px rgba(0,0,0,.18);margin-bottom:20px;position:relative;overflow:hidden}
.command-hero:after{content:"";position:absolute;width:260px;height:260px;border:1px solid rgba(103,232,249,.18);border-radius:50%;right:7%;top:-115px;box-shadow:0 0 0 28px rgba(103,232,249,.035),0 0 0 58px rgba(103,232,249,.025)}
.command-title{font-family:'Space Grotesk';font-size:clamp(27px,3.3vw,42px);line-height:1.12;font-weight:700;color:#f5faff;margin:12px 0}
.command-copy{font-size:14px;line-height:1.7;color:#c3d6e8;max-width:690px}
.command-pill{display:inline-block;border:1px solid #3b7895;border-radius:99px;padding:6px 11px;color:#8be9f7;font-size:10px;font-weight:700;letter-spacing:1.4px}
.command-side{position:relative;z-index:1;align-self:center;border:1px solid #315575;border-radius:16px;background:rgba(4,17,31,.38);padding:18px}
.command-side-label{font-size:10px;letter-spacing:1.5px;color:#8db3ce;font-weight:700}
.command-side-value{font-family:'Space Grotesk';font-size:28px;color:#f4fbff;font-weight:700;margin:8px 0 2px}
.command-side-note{font-size:12px;color:#b8cde0}
.section-head{display:flex;align-items:center;justify-content:space-between;margin:22px 0 10px}
.section-tag{font-size:10px;letter-spacing:1.5px;color:#67e8f9;font-weight:700}
.panel{background:linear-gradient(145deg,#122b43,#0b1b2d);border:1px solid #2d4964;border-radius:16px;padding:17px 18px;margin-bottom:12px}
.panel-title{font-size:14px;font-weight:700;color:#eaf4ff;margin-bottom:8px}
.panel-muted{font-size:12px;color:#a9bfd3}
.status-track{height:9px;background:#263c52;border-radius:99px;overflow:hidden;margin:10px 0}
.status-fill{height:9px;background:linear-gradient(90deg,#0ea5e9,#34d399);border-radius:99px}
.priority-row{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:11px 0;border-bottom:1px solid #263d54}
.priority-row:last-child{border-bottom:0}
.priority-name{font-size:12px;color:#e4effa;font-weight:600}
.priority-meta{font-size:11px;color:#9fb5ca;margin-top:3px}
.priority-badge{font-size:10px;font-weight:700;border-radius:99px;padding:5px 9px;background:rgba(251,113,133,.14);color:#fda4af;border:1px solid rgba(251,113,133,.35)}
@media(max-width:750px){.command-hero{grid-template-columns:1fr}.command-side{margin-top:5px}}

.stButton>button,.stFormSubmitButton>button{border-radius:10px;border:1px solid #38bdf8;background:linear-gradient(90deg,#2563eb,#0891b2);color:white;font-weight:700;min-height:42px}
div[data-testid="stTextInput"] input,div[data-testid="stTextArea"] textarea,div[data-baseweb="select"]>div{background:#0d1d30;color:#edf5ff;border-color:#35516e;border-radius:9px}
div[data-testid="stExpander"]{border:1px solid #2d4764;border-radius:12px;background:#0e2034}
</style>
""",unsafe_allow_html=True)

def hero_box(tag,title,subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{tag}</div><div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div></div>',unsafe_allow_html=True)

def card(col,icon,label,value,foot):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{icon} &nbsp; {label}</div><div class="kpi-value">{value}</div><div class="kpi-foot">{foot}</div></div>',unsafe_allow_html=True)


# Bilingual interface. Database categories/statuses remain in English for compatibility.
language = st.sidebar.selectbox("भाषा / Language", ["हिन्दी", "English"], index=0)
HI = language == "हिन्दी"
WORDS = {
    "Dashboard": "शिकायत डैशबोर्ड",
    "Submit Complaint": "शिकायत दर्ज करें",
    "AI Complaint Analyzer": "एआई शिकायत विश्लेषण",
    "Root Cause Intelligence": "मूल कारण एवं पैटर्न विश्लेषण",
    "Prevention Center": "रोकथाम एवं कार्रवाई केंद्र",
    "WORKSPACE": "मुख्य मेन्यू",
    "Prototype online": "प्रोटोटाइप सक्रिय",
    "Total reports": "कुल शिकायतें",
    "Pending": "लंबित",
    "Resolved": "निस्तारित",
    "Critical": "अति आवश्यक",
    "All registered complaints": "सभी दर्ज शिकायतें",
    "Awaiting department action": "विभागीय कार्रवाई की प्रतीक्षा",
    "Marked resolved": "निस्तारित के रूप में दर्ज",
    "Requires urgent review": "तत्काल समीक्षा आवश्यक",
    "Complaints by category": "श्रेणी के अनुसार शिकायतें",
    "Complaint volume by ward": "वार्ड के अनुसार शिकायतें",
    "Recurring signals": "बार-बार सामने आ रहे मामले",
    "Recent reports": "हाल की शिकायतें",
    "Complaint title": "शिकायत का शीर्षक",
    "Describe the problem": "समस्या का विवरण दें",
    "Ward number": "वार्ड संख्या",
    "Locality / landmark": "क्षेत्र / नजदीकी स्थान",
    "Priority": "प्राथमिकता",
    "Choose a complaint": "शिकायत चुनें",
    "Category evidence": "श्रेणी से जुड़े संकेत",
    "Similar previous complaints": "पहले दर्ज समान शिकायतें",
    "Action tracking register": "कार्रवाई रजिस्टर",
    "Create action": "कार्रवाई बनाएँ",
    "Update status": "स्थिति अपडेट करें",
}
def tr(value):
    return WORDS.get(value, value) if HI else value

st.sidebar.markdown("# 🏛️ NYAYA AI")
st.sidebar.caption("नागरिक शिकायत एवं समाधान प्रणाली")
st.sidebar.divider()
pages = {
    f"🏙️ {tr('Dashboard')}": "Dashboard",
    f"📝 {tr('Submit Complaint')}": "Submit Complaint",
    f"🧠 {tr('AI Complaint Analyzer')}": "AI Complaint Analyzer",
    f"🔎 {tr('Root Cause Intelligence')}": "Root Cause Intelligence",
    f"🛡️ {tr('Prevention Center')}": "Prevention Center",
}
page = pages[st.sidebar.radio(tr("WORKSPACE"), list(pages.keys()))]
st.sidebar.divider()
st.sidebar.success(tr("Prototype online"))
st.sidebar.caption(f"{len(df)} { 'कुल शिकायतें' if HI else 'complaint records'}")

if page=="Dashboard":
    total=len(df)
    pending=int((df.status=="Pending").sum()) if total else 0
    resolved=int((df.status=="Resolved").sum()) if total else 0
    critical=int(df.severity.isin(["Critical","High"]).sum()) if total else 0
    resolution_rate=round((resolved/total)*100) if total else 0
    urgent_label="उच्च प्राथमिकता वाले मामले" if HI else "HIGH-PRIORITY WATCH"
    hero_title="नागरिक सेवा कमांड सेंटर" if HI else "Civic Service Command Center"
    hero_copy=("शिकायतों को समझें, बार-बार आने वाली समस्याओं की पहचान करें और समय पर विभागीय कार्रवाई को प्राथमिकता दें।"
               if HI else "Turn citizen grievances into clearer service signals. Monitor recurring issues, prioritise urgent reports and coordinate preventive action.")
    side_label="आज का सेवा अवलोकन" if HI else "SERVICE SNAPSHOT"
    side_note="दर्ज शिकायतों के आधार पर" if HI else "Based on registered reports"
    st.markdown(f"""
    <div class="command-hero">
      <div>
        <span class="command-pill">🏛️ NYAYA AI &nbsp; • &nbsp; CIVIC INTELLIGENCE</span>
        <div class="command-title">{hero_title}</div>
        <div class="command-copy">{hero_copy}</div>
      </div>
      <div class="command-side">
        <div class="command-side-label">{side_label}</div>
        <div class="command-side-value">{resolution_rate}%</div>
        <div class="command-side-note">{'निस्तारण दर' if HI else 'RESOLUTION RATE'} · {resolved} / {total} {'शिकायतें' if HI else 'reports'}</div>
        <div class="status-track"><div class="status-fill" style="width:{resolution_rate}%"></div></div>
        <div class="command-side-note">{side_note}</div>
      </div>
    </div>
    """,unsafe_allow_html=True)

    st.markdown(f"<div class='section-tag'>01 / {'मुख्य संकेतक' if HI else 'KEY SERVICE INDICATORS'}</div>",unsafe_allow_html=True)
    a,b,c,d=st.columns(4)
    card(a,"📨",tr("Total reports"),total,"सभी दर्ज शिकायतें" if HI else "All registered reports")
    card(b,"⏳",tr("Pending"),pending,"कार्रवाई की प्रतीक्षा" if HI else "Awaiting action")
    card(c,"✅",tr("Resolved"),resolved,"निस्तारित शिकायतें" if HI else "Marked resolved")
    card(d,"🚨","उच्च प्राथमिकता" if HI else "High priority",critical,"तत्काल समीक्षा योग्य" if HI else "Needs closer review")

    left,right=st.columns([1.15,0.85],gap="large")
    with left:
        st.markdown(f"<div class='section-tag'>02 / {'शिकायत विश्लेषण' if HI else 'GRIEVANCE ANALYTICS'}</div>",unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader("श्रेणी के अनुसार शिकायतें" if HI else "Complaints by service category")
            if total:
                ch=df.category.value_counts().rename_axis("Category").reset_index(name="Reports")
                fig=px.pie(ch,names="Category",values="Reports",hole=.64,color="Category",color_discrete_map=COLORS)
                fig.update_traces(textposition="inside",textinfo="percent")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color="#dce8f7",legend_title="",margin=dict(t=8,b=8,l=4,r=4),height=300)
                st.plotly_chart(fig,use_container_width=True)
            else:
                st.info("शिकायत दर्ज करने या डेमो डेटा लोड करने के बाद विश्लेषण दिखाई देगा।" if HI else "Analytics will appear after reports are added.")
    with right:
        st.markdown(f"<div class='section-tag'>03 / {'स्थिति की निगरानी' if HI else 'STATUS MONITOR'}</div>",unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader("शिकायतों की स्थिति" if HI else "Complaint status")
            if total:
                for label,count,color in [
                    ("निस्तारित" if HI else "Resolved",resolved,"#34d399"),
                    ("लंबित" if HI else "Pending",pending,"#fbbf24"),
                ]:
                    pct=round(count/total*100)
                    st.markdown(f"<div style='display:flex;justify-content:space-between;font-size:12px;color:#dce8f7'><b>{label}</b><span>{count} · {pct}%</span></div><div class='status-track'><div style='height:9px;width:{pct}%;background:{color};border-radius:99px'></div></div>",unsafe_allow_html=True)
                st.caption("स्थिति का डेटा शिकायत रजिस्टर से लिया गया है।" if HI else "Status is calculated from the complaint register.")
            else:
                st.info("अभी कोई शिकायत दर्ज नहीं है।" if HI else "No reports have been registered yet.")
        with st.container(border=True):
            st.subheader("वार्ड निगरानी" if HI else "Ward activity")
            if total:
                ward_counts=df.ward.astype(str).value_counts().head(5)
                for ward,count in ward_counts.items():
                    st.markdown(f"<div class='priority-row'><div><div class='priority-name'>📍 {'वार्ड' if HI else 'Ward'} {ward}</div><div class='priority-meta'>{'दर्ज शिकायतें' if HI else 'Registered reports'}</div></div><b>{count}</b></div>",unsafe_allow_html=True)
            else:
                st.caption("डेटा उपलब्ध होने पर वार्ड गतिविधि दिखेगी।" if HI else "Ward activity will appear when reports are added.")

    st.markdown(f"<div class='section-tag'>04 / {urgent_label}</div>",unsafe_allow_html=True)
    urgent=df[df.severity.isin(["High","Critical"])].head(5) if total else pd.DataFrame()
    with st.container(border=True):
        if not urgent.empty:
            for _,item in urgent.iterrows():
                badge_text=("अति आवश्यक" if item.severity=="Critical" else "उच्च" if item.severity=="High" else item.severity) if HI else item.severity.upper()
                st.markdown(f"<div class='priority-row'><div><div class='priority-name'>#{item.id} · {item.title}</div><div class='priority-meta'>{'वार्ड' if HI else 'Ward'} {item.ward} · {item.location} · {item.category}</div></div><span class='priority-badge'>{badge_text}</span></div>",unsafe_allow_html=True)
        else:
            st.caption("कोई उच्च प्राथमिकता वाली शिकायत दर्ज नहीं है।" if HI else "No high-priority reports are currently registered.")

    l,r=st.columns([1,1],gap="large")
    with l:
        st.markdown(f"<div class='section-tag'>05 / {'बार-बार आने वाली समस्याएँ' if HI else 'RECURRING ISSUE SIGNALS'}</div>",unsafe_allow_html=True)
        with st.container(border=True):
            if not root.empty:
                st.dataframe(root[["Ward","Category","Locality","Reports","Signal Score"]].head(6),use_container_width=True,hide_index=True)
                st.caption("यह संकेत आगे जाँच के लिए हैं, सत्यापित मूल कारण नहीं।" if HI else "Signals for investigation — not verified root causes.")
            else:
                st.info("अभी दोहराए गए पैटर्न नहीं मिले।" if HI else "No recurring patterns detected yet.")
    with r:
        st.markdown(f"<div class='section-tag'>06 / {'हाल की गतिविधि' if HI else 'LATEST ACTIVITY'}</div>",unsafe_allow_html=True)
        with st.container(border=True):
            if total:
                st.dataframe(df[["id","title","category","ward","severity","status"]].head(6),use_container_width=True,hide_index=True)
            else:
                st.info("हाल की शिकायतें यहाँ दिखाई देंगी।" if HI else "Recent reports will appear here.")

    with st.expander("🧪 Fictional hackathon demo data / काल्पनिक डेमो डेटा"):
        st.write("यह केवल प्रदर्शन के लिए काल्पनिक रिकॉर्ड जोड़ता है।" if HI else "Adds illustrative records for demonstration only. These are not real citizen reports.")
        if st.session_state.get("nyaya_role") != "admin":
            st.caption("Only an admin can load demo data.")
        elif st.button("डेमो डेटा लोड करें" if HI else "Load demo dataset"):
            if demo_data():
                st.success("डेमो रिकॉर्ड जोड़ दिए गए।" if HI else "Demo records loaded.")
                st.rerun()
            else:
                st.warning("डेटाबेस में रिकॉर्ड पहले से मौजूद हैं।" if HI else "Records already exist; demo data was not duplicated.")

elif page=="Submit Complaint":
    hero_box("02 / नागरिक शिकायत" if HI else "02 / CITIZEN INTAKE","नागरिक शिकायत दर्ज करें" if HI else "Register a grievance","समस्या का विवरण दें। प्रणाली श्रेणी का सुझाव देगी, जिसकी अधिकारी द्वारा पुष्टि की जानी चाहिए।" if HI else "The system suggests a category; a human operator should verify it.")
    with st.container(border=True):
        with st.form("complaint_form",clear_on_submit=True):
            title=st.text_input(tr("Complaint title"),max_chars=120,placeholder="उदाहरण: सुबह पानी की आपूर्ति नहीं हो रही" if HI else "Example: No water supply in the morning")
            desc=st.text_area(tr("Describe the problem"),max_chars=2000,placeholder="क्या समस्या है, कब से है और किस क्षेत्र में है?" if HI else "What happened, since when, how often, and which landmark?",height=130)
            a,b,c=st.columns(3)
            ward=a.text_input(tr("Ward number"),max_chars=20,placeholder="जैसे 5" if HI else "e.g. 5")
            location=b.text_input(tr("Locality / landmark"),max_chars=120,placeholder="जैसे शांति नगर" if HI else "e.g. Shanti Nagar")
            severity_label=c.selectbox(tr("Priority"),["कम","मध्यम","उच्च","अति आवश्यक"] if HI else ["Low","Medium","High","Critical"],index=1)
            severity={"कम":"Low","मध्यम":"Medium","उच्च":"High","अति आवश्यक":"Critical"}.get(severity_label,severity_label)
            submit=st.form_submit_button("✨ शिकायत का विश्लेषण करें और दर्ज करें" if HI else "✨ Analyse & register complaint",use_container_width=True)
            if submit:
                errors = validate_complaint(title, desc, ward, location)
                if errors:
                    for error in errors:
                        st.error(error)
                else:
                    category,confidence,_,note=classify(title+" "+desc)
                    try:
                        add_complaint(title.strip(),desc.strip(),category,ward.strip(),location.strip(),severity)
                    except (ValueError, sqlite3.Error):
                        st.error("The complaint could not be saved. Please review the fields and try again.")
                    else:
                        st.success("Complaint registered.")
                        st.info(f"Suggested category: {category} · Rule-match indicator: {confidence}%")
                        st.caption(note); st.rerun()
    st.caption("डेमो के लिए केवल काल्पनिक जानकारी दें। नाम, फोन नंबर या अन्य संवेदनशील व्यक्तिगत जानकारी दर्ज न करें।" if HI else "For demos, use fictional information only. Do not enter sensitive personal details.")

elif page=="AI Complaint Analyzer":
    hero_box("03 / पाठ विश्लेषण" if HI else "03 / TEXT INTELLIGENCE","शिकायत विश्लेषण केंद्र" if HI else "Complaint analysis studio","श्रेणी के संकेतों की समीक्षा करें और पहले दर्ज शिकायतों से समानता देखें।" if HI else "Review category evidence and compare a report with earlier submissions.")
    if df.empty: st.warning("No reports yet. Add a complaint or load demo data.")
    else:
        selected=st.selectbox(tr("Choose a complaint"),df.id.tolist(),format_func=lambda x:f"#{x} · {df[df.id==x].iloc[0].title}")
        row=df[df.id==selected].iloc[0]
        category,confidence,scores,note=classify(str(row.title)+" "+str(row.description))
        a,b,c=st.columns(3); a.metric("Stored category",row.category); b.metric("Rule-match indicator",f"{confidence}%"); c.metric("Priority",row.severity)
        with st.container(border=True):
            st.markdown(f"**{row.title}**"); st.write(row.description); st.caption(f"Ward {row.ward} · {row.location} · {row.date}")
        st.subheader(tr("Category evidence"))
        chart=pd.DataFrame({"Category":list(scores.keys()),"Rule score":list(scores.values())})
        fig=px.bar(chart,x="Rule score",y="Category",orientation="h",color="Category",color_discrete_map=COLORS)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#dce8f7",showlegend=False)
        st.plotly_chart(fig,use_container_width=True); st.warning(note)
        if category!=row.category: st.info(f"Stored category: {row.category}. Current rules suggest: {category}. Review before changing.")
        st.subheader(tr("Similar previous complaints"))
        matches=similarity(df,selected)
        if matches.empty: st.info("No sufficiently similar text matches found.")
        else:
            top=matches.head(8)
            fig=px.bar(top.sort_values("Similarity"),x="Similarity",y="title",orientation="h",color="Similarity",color_continuous_scale=["#164e63","#0ea5e9","#93c5fd"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#dce8f7",coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
            st.dataframe(top[["id","title","category","ward","location","Similarity"]],use_container_width=True,hide_index=True)
        st.caption("Text similarity is not proof that two reports share the same real-world cause.")

elif page=="Root Cause Intelligence":
    hero_box("04 / PATTERN DISCOVERY","Recurring issue intelligence","Find reports sharing ward, service category and locality for targeted investigation.")
    if root.empty: st.info("At least two reports must share a ward, category and locality to form a pattern.")
    else:
        for _,item in root.iterrows():
            with st.container(border=True):
                a,b,c=st.columns([2,1,1])
                a.markdown(f"**📍 {item['Category']} · Ward {item['Ward']}**"); a.caption(item["Locality"])
                b.metric("Reports",int(item["Reports"])); c.metric("Signal score",f"{item['Signal Score']}/100")
                st.progress(min(1,float(item["Signal Score"])/100))
                st.write(f"Text similarity: {item['Similarity']}% · High/critical reports: {item['High/Critical']}")
                st.warning("यह केवल बार-बार आने वाली शिकायतों का संकेत है, सत्यापित मूल कारण नहीं। पुष्टि के लिए स्थल निरीक्षण आवश्यक है।" if HI else "Recurring-pattern signal only — not a verified root cause. Field inspection is needed.")
                st.write("**Suggested investigation:**",advice(item["Category"]))
    st.caption("Signal score is a prioritization index based on volume, text similarity and reported severity. It is not a probability.")

elif page=="Prevention Center":
    hero_box("05 / रोकथाम" if HI else "05 / PREVENTIVE GOVERNANCE","रोकथाम एवं कार्रवाई केंद्र" if HI else "Prevention action center","बार-बार सामने आ रहे मामलों को निरीक्षण और कार्रवाई के लिए दर्ज करें।" if HI else "Convert recurring signals into trackable inspection tasks.")
    if root.empty: st.info("No recurring signals available yet.")
    else:
        for _,item in root.iterrows():
            with st.container(border=True):
                l,r=st.columns([3,1])
                l.markdown(f"**🛡️ {item['Category']} · Ward {item['Ward']} · {item['Locality']}**")
                l.write(f"{item['Reports']} reports · Signal score {item['Signal Score']}/100")
                l.write(advice(item["Category"]))
                if st.session_state.get("nyaya_role") not in {"admin", "officer"}:
                    r.caption("Viewer role: read-only")
                elif r.button("＋ कार्रवाई बनाएँ" if HI else "＋ Create action",key=f"create_{item['Ward']}_{item['Category']}_{item['Locality']}"):
                    with connect() as con:
                        con.execute("INSERT INTO actions (ward,category,recommendation,status) VALUES (?,?,?,?)",
                                    (item["Ward"],item["Category"],advice(item["Category"]),"Planned"))
                    st.success("Action created."); st.rerun()
    st.subheader(tr("Action tracking register"))
    actions=get_actions()
    if actions.empty: st.caption("No preventive actions created.")
    else:
        statuses=["Planned","Inspection Scheduled","In Progress","Verified Complete"]
        for _,action in actions.iterrows():
            with st.container(border=True):
                a,b=st.columns([2,1]); a.markdown(f"**{action['category']} · Ward {action['ward']}**"); a.write(action["recommendation"])
                current=action["status"] if action["status"] in statuses else "Planned"
                new=b.selectbox("Action status",statuses,index=statuses.index(current),key=f"status_{action['id']}")
                if st.session_state.get("nyaya_role") not in {"admin", "officer"}:
                    b.caption("Viewer role: read-only")
                elif b.button("स्थिति अपडेट करें" if HI else "Update status",key=f"update_{action['id']}"):
                    with connect() as con: con.execute("UPDATE actions SET status=? WHERE id=?",(new,action["id"]))
                    st.success("Status updated."); st.rerun()

st.sidebar.divider()
st.sidebar.caption("NYAYA AI · प्रारूप — सभी सुझावों की अधिकारी द्वारा पुष्टि आवश्यक है।" if HI else "NYAYA AI · Prototype — verify all suggestions with a human reviewer.")
st.sidebar.warning("डेमो में वास्तविक नाम, फोन, पता या संवेदनशील जानकारी न डालें।" if HI else "Prototype security notice: do not enter real names, phone numbers, exact home addresses or sensitive personal data. Authentication, encryption and production hosting are not yet implemented.")
