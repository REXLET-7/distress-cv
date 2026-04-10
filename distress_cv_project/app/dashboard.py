import streamlit as st
import pandas as pd
from db import init_db, fetch_alerts

st.set_page_config(page_title="Distress Control Center", layout="wide")

st.title("Distress Control Center Dashboard")
st.write("System is running.")

init_db()
rows = fetch_alerts(limit=100)

if rows:
    df = pd.DataFrame(
        rows,
        columns=["timestamp", "label", "message", "priority", "confidence"]
    )
    st.subheader("Recent Alerts")
    st.dataframe(df, use_container_width=True)
else:
    st.info("No alerts yet. Run gesture detection first.")