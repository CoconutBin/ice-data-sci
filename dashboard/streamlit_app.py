import streamlit as st

st.set_page_config(
    page_title="Bangkok Traffic Explorer",
    page_icon="🦄",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/overview.py", title="Predict Traffic", icon="🚦", default=True),
    st.Page("pages/insights.py", title="Insights", icon="📊"),
    st.Page("pages/map.py", title="Map", icon="🗺️"),
    st.Page("pages/correlation.py", title="Correlation", icon="📈"),
]

pg = st.navigation(pages)
pg.run()