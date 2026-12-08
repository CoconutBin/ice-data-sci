import streamlit as st

# Define pages from separate files
pages = [
    st.Page("pages/overview.py", title="Overview", icon="🦄", default=True),
    st.Page("pages/map.py", title="Map", icon="🗺️"),
    st.Page("pages/correlation.py", title="Correlation", icon="📈"),
]

# # Shared sidebar elements appear across all pages
# with st.sidebar:

    
pg = st.navigation(pages)


pg.run()