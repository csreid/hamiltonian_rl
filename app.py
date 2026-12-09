"""All the Streamlit apps in one place.

    streamlit run app.py

Each page is still runnable on its own with ``streamlit run <page>.py``.
"""

import streamlit as st

st.navigation([
    st.Page("car_path_planner.py", title="Car path MPPI", icon="🏎️", default=True),
    st.Page("pendulum_planner.py", title="Pendulum MPPI planner", icon="🎯"),
    st.Page("pendulum_dreamer.py", title="Pendulum dreamer", icon="💭"),
    st.Page("pendulum_feature_explorer.py", title="Pendulum feature explorer", icon="🔍"),
]).run()
