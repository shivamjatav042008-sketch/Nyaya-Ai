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
