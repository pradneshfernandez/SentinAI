import streamlit as st
import pandas as pd
import time
import plotly.express as px
from database import Database

st.set_page_config(page_title="SentinAI Dashboard", layout="wide")

st.title("SentinAI: Industrial Quality Assurance Dashboard")

# Initialize Database
db = Database()

# Placeholders for real-time metrics
col1, col2 = st.columns(2)
with col1:
    st.header("Recent Defects")
    recent_defects_placeholder = st.empty()

with col2:
    st.header("Defect Statistics")
    stats_placeholder = st.empty()

def load_data():
    rows = db.get_recent_defects(limit=50)
    if not rows:
        return pd.DataFrame(columns=['id', 'timestamp', 'class_id', 'confidence'])
    df = pd.DataFrame(rows, columns=['id', 'timestamp', 'class_id', 'confidence'])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

# Auto-refresh loop
if st.checkbox('Enable Real-time Updates', value=True):
    while True:
        df = load_data()
        
        with recent_defects_placeholder.container():
            if not df.empty:
                st.dataframe(df[['timestamp', 'class_id', 'confidence']].head(10), use_container_width=True)
            else:
                st.info("No defects logged yet.")

        with stats_placeholder.container():
            if not df.empty:
                # Count by class
                class_counts = df['class_id'].value_counts().reset_index()
                class_counts.columns = ['class_id', 'count']
                fig = px.bar(class_counts, x='class_id', y='count', title="Defects by Class")
                st.plotly_chart(fig, use_container_width=True, key=f"bar_{time.time()}")
                
                # Confidence trend
                fig2 = px.line(df, x='timestamp', y='confidence', title="Confidence Trend")
                st.plotly_chart(fig2, use_container_width=True, key=f"line_{time.time()}")
            else:
                st.info("Waiting for data...")
        
        time.sleep(1)
else:
    st.write("Real-time updates paused.")
