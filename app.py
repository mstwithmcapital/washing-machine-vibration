"""Entry point for cloud deployments.

Some hosting platforms (Streamlit Cloud, Hugging Face Spaces) look for `app.py`.
This file simply imports the Streamlit app module so the existing `streamlit_app.py`
is executed on startup.
"""
from streamlit_app import *
