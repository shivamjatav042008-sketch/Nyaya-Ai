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

RULES = {
    "Water Supply": {
        "phrases": ["no water supply", "water shortage", "pipeline leak", "low water pressure",
                    "dirty water", "water leakage", "paani nahi", "pani nahi", "nal mein paani"],
        "words": ["water", "pipeline", "leak", "tap", "paani", "pani"]
    },
    "Road & Transport": {
        "phrases": ["road damage", "damaged road", "large pothole", "traffic jam",
                    "broken road", "sadak kharab", "sadak mein gaddhe"],
        "words": ["road", "pothole", "traffic", "bridge", "footpath", "sadak", "gaddha"]
    },
    "Electricity": {
        "phrases": ["power cut", "power outage", "no electricity", "street lights not working",
                    "transformer fault", "bijli nahi", "light nahi"],
        "words": ["electricity", "power", "light", "wire", "transformer", "bijli", "voltage"]
    },
    "Sanitation": {
        "phrases": ["garbage not collected", "overflowing dustbin", "drain blockage",
                    "sewage overflow", "kachra nahi", "naali band"],
        "words": ["garbage", "waste", "dustbin", "drain", "sewage", "kachra", "naali"]
    },
    "Public Safety": {
        "phrases": ["unsafe area", "open manhole", "fallen electric wire", "dangerous building",
                    "public safety", "khula manhole"],
        "words": ["safety", "danger", "security", "unsafe", "manhole", "crime", "suraksha"]
    },
}
COLORS = {"Water Supply":"#38BDF8","Road & Transport":"#F59E0B","Electricity":"#A78BFA",
          "Sanitation":"#34D399","Public Safety":"#FB7185","Other":"#94A3B8"}

def connect():
    return sqlite3.connect(DB, timeout=20)

def initialize():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, description TEXT, category TEXT,
            ward TEXT, location TEXT, severity TEXT, status TEXT, date TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ward TEXT, category TEXT,
            recommendation TEXT, status TEXT)""")

def get_complaints():
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM complaints ORDER BY id DESC", con)

def get_actions():
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM actions ORDER BY id DESC", con)

def clean(text):
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\u0900-\u097f\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def classify(text):
    """Transparent weighted rules; confidence is a heuristic, not a probability."""
    text = clean(text)
    scores = {}
    for category, rules in RULES.items():
        phrase_score = sum(3 for p in rules["phrases"] if re.search(r"(?<!\w)"+re.escape(clean(p))+r"(?!\w)", text))
        word_score = sum(1 for w in rules["words"] if re.search(r"(?<!\w)"+re.escape(w)+r"(?!\w)", text))
        scores[category] = phrase_score + word_score
    ranked = sorted(scores.items(), key=lambda x:x[1], reverse=True)
    best, top = ranked[0]
    second = ranked[1][1]
    if top == 0:
        return "Other", 0, scores, "No clear category evidence. Manual review required."
    evidence = min(top/6, 1)
    separation = max(0, (top-second)/max(top,1))
    confidence = round(100*(.65*evidence+.35*separation))
    note = ("Ambiguous match — operator review required." if top == second or confidence < 40
            else "Moderate match — review recommended." if confidence < 65
            else "Strong rule match — verify before official assignment.")
    return best, confidence, scores, note

def add_complaint(title, description, category, ward, location, severity):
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
    total=len(df); pending=int((df.status=="Pending").sum()) if total else 0
    resolved=int((df.status=="Resolved").sum()) if total else 0
    critical=int((df.severity=="Critical").sum()) if total else 0
    hero_box("01 / अवलोकन" if HI else "01 / OVERVIEW","नागरिक शिकायत एवं सेवा निगरानी केंद्र" if HI else "Grievance Intelligence Command Center","नागरिकों की शिकायतें, बार-बार सामने आ रही समस्याएँ और विभागीय कार्रवाई एक ही स्थान पर देखें।" if HI else "A unified view of citizen reports, recurring patterns and preventive action.")
    a,b,c,d=st.columns(4)
    card(a,"📨",tr("Total reports"),total,tr("All registered complaints"))
    card(b,"⏳",tr("Pending"),pending,tr("Awaiting department action"))
    card(c,"✅",tr("Resolved"),resolved,tr("Marked resolved"))
    card(d,"🚨",tr("Critical"),critical,tr("Requires urgent review"))
    l,r=st.columns(2)
    with l:
        st.markdown("<div class='kicker'>02 / SERVICE MIX</div>",unsafe_allow_html=True); st.subheader(tr("Complaints by category"))
        if total:
            ch=df.category.value_counts().rename_axis("Category").reset_index(name="Reports")
            fig=px.pie(ch,names="Category",values="Reports",hole=.68,color="Category",color_discrete_map=COLORS)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color="#dce8f7",legend_title="",margin=dict(t=8,b=8))
            st.plotly_chart(fig,use_container_width=True)
        else: st.info("Submit a complaint or load fictional demo data.")
    with r:
        st.markdown("<div class='kicker'>03 / WARD MONITOR</div>",unsafe_allow_html=True); st.subheader(tr("Complaint volume by ward"))
        if total:
            ch=df.ward.value_counts().rename_axis("Ward").reset_index(name="Reports")
            fig=px.bar(ch,x="Ward",y="Reports",text="Reports",color="Reports",color_continuous_scale=["#164e63","#0ea5e9","#93c5fd"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#dce8f7",coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
        else: st.info("Ward analytics will appear after complaints are added.")
    st.markdown("<div class='kicker'>04 / RECURRING SIGNALS</div>",unsafe_allow_html=True)
    if not root.empty: st.dataframe(root,use_container_width=True,hide_index=True)
    else: st.info("No repeated ward/category/locality clusters detected yet.")
    st.markdown("<div class='kicker'>05 / RECENT REPORTS</div>",unsafe_allow_html=True)
    if total: st.dataframe(df[["id","title","category","ward","location","severity","status","date"]].head(8),use_container_width=True,hide_index=True)
    with st.expander("🧪 Fictional hackathon demo data"):
        st.write("Adds nine illustrative records. They are not real citizen reports.")
        if st.button("Load demo dataset"):
            if demo_data(): st.success("Demo records loaded."); st.rerun()
            else: st.warning("Database already contains records; demo data was not duplicated.")

elif page=="Submit Complaint":
    hero_box("02 / नागरिक शिकायत" if HI else "02 / CITIZEN INTAKE","नागरिक शिकायत दर्ज करें" if HI else "Register a grievance","समस्या का विवरण दें। प्रणाली श्रेणी का सुझाव देगी, जिसकी अधिकारी द्वारा पुष्टि की जानी चाहिए।" if HI else "The system suggests a category; a human operator should verify it.")
    with st.container(border=True):
        with st.form("complaint_form",clear_on_submit=True):
            title=st.text_input(tr("Complaint title"),placeholder="उदाहरण: सुबह पानी की आपूर्ति नहीं हो रही" if HI else "Example: No water supply in the morning")
            desc=st.text_area(tr("Describe the problem"),placeholder="क्या समस्या है, कब से है और किस क्षेत्र में है?" if HI else "What happened, since when, how often, and which landmark?",height=130)
            a,b,c=st.columns(3)
            ward=a.text_input(tr("Ward number"),placeholder="जैसे 5" if HI else "e.g. 5")
            location=b.text_input(tr("Locality / landmark"),placeholder="जैसे शांति नगर" if HI else "e.g. Shanti Nagar")
            severity_label=c.selectbox(tr("Priority"),["कम","मध्यम","उच्च","अति आवश्यक"] if HI else ["Low","Medium","High","Critical"],index=1)
            severity={"कम":"Low","मध्यम":"Medium","उच्च":"High","अति आवश्यक":"Critical"}.get(severity_label,severity_label)
            submit=st.form_submit_button("✨ शिकायत का विश्लेषण करें और दर्ज करें" if HI else "✨ Analyse & register complaint",use_container_width=True)
            if submit:
                if not all([title.strip(),desc.strip(),ward.strip(),location.strip()]): st.error("Please complete all fields.")
                else:
                    category,confidence,_,note=classify(title+" "+desc)
                    add_complaint(title.strip(),desc.strip(),category,ward.strip(),location.strip(),severity)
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
                if r.button("＋ कार्रवाई बनाएँ" if HI else "＋ Create action",key=f"create_{item['Ward']}_{item['Category']}_{item['Locality']}"):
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
                if b.button("स्थिति अपडेट करें" if HI else "Update status",key=f"update_{action['id']}"):
                    with connect() as con: con.execute("UPDATE actions SET status=? WHERE id=?",(new,action["id"]))
                    st.success("Status updated."); st.rerun()

st.sidebar.divider()
st.sidebar.caption("NYAYA AI · प्रारूप — सभी सुझावों की अधिकारी द्वारा पुष्टि आवश्यक है।" if HI else "NYAYA AI · Prototype — verify all suggestions with a human reviewer.")
