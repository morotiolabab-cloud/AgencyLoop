import json
import re
from collections import Counter
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AgencyLoop",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CONSTANTS
# =========================================================

CATEGORIES = ["Control", "Influence", "Concern"]
PRIVACY_THRESHOLD = 8

CATEGORY_DETAILS = {
    "Control": {
        "definition": "Something you can directly decide, change, or do yourself.",
        "example": "I can choose how I prepare for a meeting.",
        "action": "Identify a specific action you can take.",
    },
    "Influence": {
        "definition": (
            "Something you cannot decide alone, but may be able to shape "
            "through communication, collaboration, or a request."
        ),
        "example": "I may influence the meeting agenda by suggesting topics.",
        "action": "Identify who you could speak with and what you could request.",
    },
    "Concern": {
        "definition": (
            "Something affecting you that is currently outside your direct "
            "authority or realistic influence."
        ),
        "example": "I cannot directly control a company-wide budget.",
        "action": (
            "Identify support, escalation, or coping options without implying "
            "that the issue is the employee's fault."
        ),
    },
}


# =========================================================
# SESSION STATE
# =========================================================

def initialize_state():
    defaults = {
        "pending_response": None,
        "confirmed_responses": [],
        "latest_confirmation": None,
        "classification_mode": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


# =========================================================
# AI AND FALLBACK CLASSIFICATION
# =========================================================

def get_api_key():
    """
    Reads the API key from Streamlit Secrets.
    The key must never be written directly into this source file.
    """
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


def get_model_name():
    """
    Allows the model to be changed through Streamlit Secrets.
    """
    try:
        return st.secrets.get("OPENAI_MODEL", "gpt-4o-mini")
    except FileNotFoundError:
        return "gpt-4o-mini"


def validate_concern(text):
    cleaned = " ".join(text.split())

    if not cleaned:
        return False, "Please enter a fictional workplace concern."

    if len(cleaned) < 10:
        return False, "Please provide a little more detail."

    if len(cleaned) > 1000:
        return False, "Please limit the concern to 1,000 characters."

    return True, cleaned


def rule_based_classification(concern):
    """
    Transparent fallback used if an OpenAI API key is unavailable
