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


st.set_page_config(
    page_title="AgencyLoop",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORIES = ["Control", "Influence", "Concern"]
PRIVACY_THRESHOLD = 8

CATEGORY_DETAILS = {
    "Control": {
        "definition": "Something you can directly decide, change, or do yourself.",
        "example": "I can choose how I prepare for a meeting.",
        "action": "Identify one specific action you can take.",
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
            "Identify support or escalation options without implying that "
            "the issue is the employee's fault."
        ),
    },
}


def initialize_state():
    defaults = {
        "pending_response": None,
        "confirmed_responses": [],
        "latest_confirmation": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


def get_api_key():
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


def get_model_name():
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
    text = concern.lower()

    concern_terms = [
        "company-wide",
        "company wide",
        "budget",
        "executive",
        "corporate policy",
        "layoff",
        "restructure",
        "regulation",
        "economy",
        "industry",
        "headquarters",
    ]

    control_terms = [
        "my schedule",
        "how i prepare",
        "my preparation",
        "my priorities",
        "my task list",
        "my communication",
        "my workflow",
        "take notes",
        "organize",
        "plan my",
    ]

    if any(term in text for term in concern_terms):
        category = "Concern"
        explanation = (
            "The issue appears to involve an organization-level decision "
            "or condition outside the employee's direct authority."
        )
        confidence = "medium"

    elif any(term in text for term in control_terms):
        category = "Control"
        explanation = (
            "The issue appears to include an action the employee can "
            "directly decide or change."
        )
        confidence = "medium"

    else:
        category = "Influence"
        explanation = (
            "The issue appears to involve other people or shared decisions "
            "that the employee may shape but cannot decide alone."
        )
        confidence = "low"

    return {
        "category": category,
        "explanation": explanation,
        "confidence": confidence,
        "mode": "Rule-based fallback",
    }


def extract_json_object(text):
    cleaned = text.strip()

    cleaned = re.sub(
        r"^```(?:json)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    cleaned = re.sub(r"```$", "", cleaned).strip()

    match = re.search(
        r"\{.*\}",
        cleaned,
        flags=re.DOTALL,
    )

    if not match:
        raise ValueError("No JSON object was returned.")

    return json.loads(match.group(0))


def classify_with_ai(concern):
    api_key = get_api_key()

    if not api_key or OpenAI is None:
        return rule_based_classification(concern)

    client = OpenAI(api_key=api_key)

    instructions = (
        "Classify the fictional workplace concern for an educational "
        "employee-agency prototype. Use exactly one category: Control, "
        "Influence, or Concern. Control means the employee can directly "
        "decide, change, or perform the action. Influence means the employee "
        "cannot decide alone but may shape the outcome through communication, "
        "collaboration, a request, or escalation. Concern means the issue is "
        "outside the employee's direct authority or realistic influence. "
        "Do not give legal, medical, crisis, or employment-decision advice. "
        "Do not infer identity or protected characteristics. Return only a "
        "valid JSON object with three fields: category, explanation, and "
        "confidence. Category must be Control, Influence, or Concern. "
        "Explanation must be no more than 45 words. Confidence must be low, "
        "medium, or high."
    )

    try:
        response = client.responses.create(
            model=get_model_name(),
            instructions=instructions,
            input=concern,
        )

        data = extract_json_object(response.output_text)

        category = str(
            data.get("category", "")
        ).strip().title()

        confidence = str(
            data.get("confidence", "low")
        ).strip().lower()

        explanation = str(
            data.get("explanation", "")
        ).strip()

        if category not in CATEGORIES:
            raise ValueError("The model returned an invalid category.")

        if confidence not in {"low", "medium", "high"}:
            confidence = "low"

        if not explanation:
            explanation = "The model did not provide an explanation."

        return {
            "category": category,
            "explanation": explanation,
            "confidence": confidence,
            "mode": "OpenAI-assisted classification",
        }

    except Exception:
        fallback = rule_based_classification(concern)

        fallback["explanation"] += (
            " The AI service was unavailable, so the transparent fallback "
            "classifier was used."
        )

        return fallback


def save_confirmed_response(selected_category):
    pending = st.session_state.pending_response

    if pending is None:
        return

    confirmed = {
        "concern": pending["concern"],
        "ai_category": pending["suggested_category"],
        "final_category": selected_category,
        "explanation": pending["explanation"],
        "confidence": pending["confidence"],
        "classification_mode": pending["classification_mode"],
        "submitted_at": pending["submitted_at"],
        "confirmed_at": datetime.now(timezone.utc).isoformat(),
        "was_overridden": (
            selected_category != pending["suggested_category"]
        ),
        "is_demo": False,
    }

    st.session_state.confirmed_responses.append(confirmed)
    st.session_state.latest_confirmation = confirmed
    st.session_state.pending_response = None


def load_fictional_demo_data():
    fictional_examples = [
        (
            "I can change how I organize my work before the weekly meeting.",
            "Control",
        ),
        (
            "I can prepare a written list of priorities before speaking "
            "with my supervisor.",
            "Control",
        ),
        (
            "I may ask the team to reduce duplicate status meetings.",
            "Influence",
        ),
        (
            "I can suggest adding workload planning to the next team agenda.",
            "Influence",
        ),
        (
            "I can ask coworkers to agree on response-time expectations.",
            "Influence",
        ),
        (
            "I cannot directly change the company-wide annual budget.",
            "Concern",
        ),
        (
            "I cannot decide whether the organization opens another office.",
            "Concern",
        ),
        (
            "I cannot control a new regulation affecting the organization.",
            "Concern",
        ),
    ]

    now = datetime.now(timezone.utc).isoformat()
    demo_records = []

    for concern, category in fictional_examples:
        demo_records.append(
            {
                "concern": concern,
                "ai_category": category,
                "final_category": category,
                "explanation": (
                    "Fictional record loaded for dashboard demonstration."
                ),
                "confidence": "not applicable",
                "classification_mode": "Fictional demo data",
                "submitted_at": now,
                "confirmed_at": now,
                "was_overridden": False,
                "is_demo": True,
            }
        )

    st.session_state.confirmed_responses = demo_records
    st.session_state.pending_response = None
    st.session_state.latest_confirmation = None


def clear_session_data():
    st.session_state.confirmed_responses = []
    st.session_state.pending_response = None
    st.session_state.latest_confirmation = None


st.title("AgencyLoop")
st.subheader("AI-supported workplace agency check-in")

st.info(
    "Academic demonstration: use only fictional workplace concerns. "
    "Do not enter names, health information, allegations, confidential "
    "business information, or other identifying details."
)

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Employee Check-In",
        "Review Classification",
        "Manager Dashboard",
        "Privacy & Governance",
        "Prototype Status",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    f"Confirmed responses in this browser session: "
    f"{len(st.session_state.confirmed_responses)}"
)

if get_api_key() and OpenAI is not None:
    st.sidebar.success("AI classification is available.")

else:
    st.sidebar.warning(
        "AI key is not configured. The app will use its transparent "
        "rule-based fallback."
    )


if page == "Home":
    st.header("What AgencyLoop does")

    st.write(
        "AgencyLoop helps a user describe a fictional workplace challenge, "
        "review an AI-suggested Circle of Control category, and correct the "
        "suggestion before the response contributes to an aggregate dashboard."
    )

    st.write(
        "The application does not make employment decisions and does not "
        "determine whether a concern is valid. The categories are reflective "
        "prompts, not employee-performance scores."
    )

    st.subheader("Understand the three categories")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Control")
        st.write(
            CATEGORY_DETAILS["Control"]["definition"]
        )
        st.success(
            CATEGORY_DETAILS["Control"]["example"]
        )

    with col2:
        st.markdown("### Influence")
        st.write(
            CATEGORY_DETAILS["Influence"]["definition"]
        )
        st.warning(
            CATEGORY_DETAILS["Influence"]["example"]
        )

    with col3:
        st.markdown("### Concern")
        st.write(
            CATEGORY_DETAILS["Concern"]["definition"]
        )
        st.error(
            CATEGORY_DETAILS["Concern"]["example"]
        )

    st.subheader("How the workflow works")

    st.markdown(
        "1. Enter a fictional workplace concern.\n"
        "2. Receive an AI-assisted or fallback category suggestion.\n"
        "3. Review the explanation and change the category if needed.\n"
        "4. Confirm the final category.\n"
        "5. View aggregates after the eight-response threshold is reached."
    )

    st.caption(
        "Classifying an issue does not resolve it and should not replace "
        "human review, organizational reporting channels, or emergency support."
    )


elif page == "Employee Check-In":
    st.header("Employee Check-In")

    st.write(
        "Describe one fictional workplace challenge without including names "
        "or identifying information."
    )

    with st.expander("Need an example?"):
        st.write(
            "Example: I may be able to ask my team to combine two recurring "
            "meetings, but I cannot make that decision alone."
        )

    with st.form(
        "check_in_form",
        clear_on_submit=False,
    ):
        concern = st.text_area(
            "Fictional workplace concern",
            max_chars=1000,
            height=160,
            placeholder=(
                "Example: I want to suggest a clearer meeting agenda, "
                "but the team decides it together."
            ),
        )

        consent = st.checkbox(
            "I confirm that this is fictional and contains no identifying "
            "or confidential information."
        )

        submitted = st.form_submit_button(
            "Classify concern",
            type="primary",
        )

    if submitted:
        is_valid, result = validate_concern(concern)

        if not consent:
            st.error(
                "Please confirm that the concern is fictional and contains "
                "no identifying or confidential information."
            )

        elif not is_valid:
            st.error(result)

        else:
            with st.spinner("Classifying the concern..."):
                classification = classify_with_ai(result)

            st.session_state.pending_response = {
                "concern": result,
                "suggested_category": classification["category"],
                "explanation": classification["explanation"],
                "confidence": classification["confidence"],
                "classification_mode": classification["mode"],
                "submitted_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            st.session_state.latest_confirmation = None

    if st.session_state.pending_response:
        pending = st.session_state.pending_response

        st.success("Classification generated.")

        st.metric(
            "Suggested category",
            pending["suggested_category"],
        )

        st.write(
            f"**Reason:** {pending['explanation']}"
        )

        st.write(
            f"**Confidence:** "
            f"{pending['confidence'].title()}"
        )

        st.caption(
            f"Method used: {pending['classification_mode']}. "
            "The suggestion is not final until the user reviews it."
        )

        st.info(
            "Use Review Classification in the sidebar to accept or change "
            "the suggestion."
        )


elif page == "Review Classification":
    st.header("Review Classification")

    pending = st.session_state.pending_response

    if pending is None:
        st.info(
            "No concern is waiting for review. Submit one from Employee "
            "Check-In first."
        )

        if st.session_state.latest_confirmation:
            latest = st.session_state.latest_confirmation

            st.success(
                f"Most recent confirmed category: "
                f"{latest['final_category']}"
            )

    else:
        st.write("**Your fictional concern:**")
        st.info(pending["concern"])

        suggestion_col, confidence_col = st.columns(2)

        with suggestion_col:
            st.metric(
                "Suggested category",
                pending["suggested_category"],
            )

        with confidence_col:
            st.metric(
                "AI confidence",
                pending["confidence"].title(),
            )

        st.write(
            f"**Explanation:** {pending['explanation']}"
        )

        default_index = CATEGORIES.index(
            pending["suggested_category"]
        )

        selected_category = st.radio(
            "Choose the category that best matches your understanding",
            CATEGORIES,
            index=default_index,
            horizontal=True,
        )

        st.caption(
            CATEGORY_DETAILS[selected_category]["definition"]
        )

        st.write(
            f"**Example:** "
            f"{CATEGORY_DETAILS[selected_category]['example']}"
        )

        st.write(
            f"**Reflection prompt:** "
            f"{CATEGORY_DETAILS[selected_category]['action']}"
        )

        st.warning(
            "Human review controls the final category. The AI suggestion "
            "does not override the user's selection."
        )

        if st.button(
            "Confirm final category",
            type="primary",
        ):
            save_confirmed_response(selected_category)

            st.success(
                f"Response confirmed as {selected_category}. "
                "The aggregate dashboard has been updated."
            )

            if (
                st.session_state.latest_confirmation
                and st.session_state.latest_confirmation[
                    "was_overridden"
                ]
            ):
                st.info(
                    "The user changed the AI suggestion. This correction is "
                    "recorded for aggregate validation."
                )


elif page == "Manager Dashboard":
    st.header("Aggregate Demonstration Dashboard")

    responses = st.session_state.confirmed_responses
    response_count = len(responses)

    st.warning(
        "This dashboard summarizes only fictional responses currently held "
        "in this browser session. It is not a protected manager account and "
        "does not contain stored employee evidence."
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Confirmed responses",
            response_count,
        )

    with metric2:
        st.metric(
            "Display threshold",
            PRIVACY_THRESHOLD,
        )

    with metric3:
        st.metric(
            "Responses still needed",
            max(
                PRIVACY_THRESHOLD - response_count,
                0,
            ),
        )

    if response_count < PRIVACY_THRESHOLD:
        st.warning(
            f"Aggregate results are hidden. The demonstration threshold is "
            f"{PRIVACY_THRESHOLD} responses, and this session currently has "
            f"{response_count}."
        )

        st.progress(
            min(
                response_count / PRIVACY_THRESHOLD,
                1.0,
            )
        )

        st.write(
            "For a demonstration, submit additional fictional responses or "
            "load eight clearly labelled fictional records."
        )

        if st.button(
            "Load 8 fictional demo responses"
        ):
            load_fictional_demo_data()
            st.rerun()

    else:
        counts = Counter(
            response["final_category"]
            for response in responses
        )

        control_count = counts.get("Control", 0)
        influence_count = counts.get("Influence", 0)
        concern_count = counts.get("Concern", 0)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Control",
                control_count,
            )

        with col2:
            st.metric(
                "Influence",
                influence_count,
            )

        with col3:
            st.metric(
                "Concern",
                concern_count,
            )

        chart_data = pd.DataFrame(
            {
                "Category": CATEGORIES,
                "Responses": [
                    control_count,
                    influence_count,
                    concern_count,
                ],
            }
        ).set_index("Category")

        st.subheader(
            "Aggregate category distribution"
        )

        st.bar_chart(chart_data)

        override_count = sum(
            1
            for response in responses
            if response["was_overridden"]
        )

        demo_count = sum(
            1
            for response in responses
            if response["is_demo"]
        )

        st.subheader("Validation signals")

        validation1, validation2 = st.columns(2)

        with validation1:
            st.metric(
                "User corrections to suggestions",
                override_count,
            )

        with validation2:
            st.metric(
                "Fictional demo records",
                demo_count,
            )

        st.caption(
            "A correction indicates disagreement with a suggestion; it does "
            "not establish that the user or AI was objectively correct."
        )

        if demo_count:
            st.info(
                "This view includes clearly labelled fictional demonstration "
                "records. Do not describe the values as real employee data."
            )

    st.divider()

    if st.button("Clear all session data"):
        clear_session_data()
        st.rerun()


elif page == "Privacy & Governance":
    st.header(
        "Privacy, Ethics, and Governance"
    )

    privacy_rows = [
        {
            "Data used": (
                "Fictional workplace concern text"
            ),
            "Who can view it now": (
                "Person using this browser session; "
                "no real role restriction"
            ),
            "Where it persists": (
                "Streamlit Session State"
            ),
            "Retention/deletion behavior": (
                "Available during session; clear button removes it"
            ),
            "Proposed production control": (
                "Encryption, access controls, retention schedule"
            ),
        },
        {
            "Data used": (
                "AI-suggested category and explanation"
            ),
            "Who can view it now": (
                "Person using this browser session"
            ),
            "Where it persists": (
                "Streamlit Session State"
            ),
            "Retention/deletion behavior": (
                "Available during session; not a durable audit record"
            ),
            "Proposed production control": (
                "Protected logging and formal model monitoring"
            ),
        },
        {
            "Data used": (
                "User-confirmed category"
            ),
            "Who can view it now": (
                "Person using this session; aggregate demo view"
            ),
            "Where it persists": (
                "Streamlit Session State"
            ),
            "Retention/deletion behavior": (
                "Cleared manually or when session is no longer retained"
            ),
            "Proposed production control": (
                "Role-based aggregate access and tested suppression"
            ),
        },
        {
            "Data used": (
                "Names or employee identifiers"
            ),
            "Who can view it now": (
                "Not intentionally collected"
            ),
            "Where it persists": (
                "Not applicable"
            ),
            "Retention/deletion behavior": (
                "Not applicable"
            ),
            "Proposed production control": (
                "Continue excluding identifiers unless necessary"
            ),
        },
    ]

    st.dataframe(
        pd.DataFrame(privacy_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Human review and appeal")

    st.markdown(
        "- The user reviews every suggested category before confirmation.\n"
        "- The user may override the suggestion.\n"
        "- Results must not be used for discipline, compensation, promotion, "
        "termination, or individual performance assessment.\n"
        "- Serious safety, harassment, discrimination, or legal concerns "
        "should go through appropriate human reporting and support channels."
    )

    st.subheader("Monitoring")

    st.markdown(
        "Monitor the percentage of suggestions users change, repeated failure "
        "patterns, API errors, fallback use, confusing explanations, "
        "accessibility barriers, and harmful or inappropriate output."
    )

    st.subheader("Stop rules")

    st.error(
        "Stop the demonstration or disable AI classification if personal data "
        "is exposed, harmful output is repeated, the dashboard reveals "
        "information below the threshold, or users treat the tool as a "
        "substitute for formal reporting or professional judgment."
    )


elif page == "Prototype Status":
    st.header(
        "Current Implementation Status"
    )

    status_rows = [
        {
            "Feature": "Employee check-in",
            "Works now": "Yes",
            "Simulated": "No",
            "Planned": "Production data controls",
            "Evidence/limit": (
                "Accepts and validates fictional text in current session"
            ),
        },
        {
            "Feature": "AI category suggestion",
            "Works now": (
                "Yes, when API key is configured"
            ),
            "Simulated": (
                "Rule-based fallback if unavailable"
            ),
            "Planned": "Formal model evaluation",
            "Evidence/limit": (
                "Returns category, explanation, confidence, and method"
            ),
        },
        {
            "Feature": "Category review",
            "Works now": "Yes",
            "Simulated": "No",
            "Planned": "Expanded usability study",
            "Evidence/limit": (
                "User may accept or override every suggestion"
            ),
        },
        {
            "Feature": "Manager dashboard",
            "Works now": (
                "Session aggregate calculation"
            ),
            "Simulated": (
                "Manager role and fictional demo records"
            ),
            "Planned": (
                "Authenticated role-based access"
            ),
            "Evidence/limit": (
                "Current page is not manager-only protection"
            ),
        },
        {
            "Feature": "Privacy threshold",
            "Works now": (
                "Display hidden below 8"
            ),
            "Simulated": (
                "Policy value is illustrative"
            ),
            "Planned": (
                "Risk-based threshold validation"
            ),
            "Evidence/limit": (
                "Works on current session records only"
            ),
        },
        {
            "Feature": "Persistent storage",
            "Works now": "No",
            "Simulated": "No",
            "Planned": (
                "Secure approved database"
            ),
            "Evidence/limit": (
                "Session State is not an employee record system"
            ),
        },
        {
            "Feature": "Authentication",
            "Works now": "No",
            "Simulated": "No",
            "Planned": (
                "Identity provider and role controls"
            ),
            "Evidence/limit": (
                "Public demonstration has no manager login"
            ),
        },
    ]

    st.dataframe(
        pd.DataFrame(status_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "Issue → change → check → result/limit"
    )

    change_rows = [
        {
            "Issue": (
                "Category wording may be ambiguous"
            ),
            "Change": (
                "Added definitions and meeting examples"
            ),
            "Check": (
                "Ask a volunteer to explain all three categories"
            ),
            "Result/limit": (
                "Record actual wording before claiming improvement"
            ),
        },
        {
            "Issue": (
                "Original form did not classify submitted text"
            ),
            "Change": (
                "Connected submission to AI-assisted classification"
            ),
            "Check": (
                "Submit fictional examples across all categories"
            ),
            "Result/limit": (
                "User review remains required because AI may be wrong"
            ),
        },
        {
            "Issue": (
                "Dashboard previously used hardcoded metrics"
            ),
            "Change": (
                "Counts confirmed session responses"
            ),
            "Check": (
                "Confirm or load eight fictional responses"
            ),
            "Result/limit": (
                "Data is session-scoped, not stored employee evidence"
            ),
        },
        {
            "Issue": (
                "Privacy language overstated protection"
            ),
            "Change": (
                "Added current-state privacy table and warning"
            ),
            "Check": (
                "Compare claims with actual controls"
            ),
            "Result/limit": (
                "Authentication and manager-only access remain planned"
            ),
        },
    ]

    st.dataframe(
        pd.DataFrame(change_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "Replace the category-retest result in your final report with the "
        "volunteer's actual observation. Do not describe a proposed test as "
        "completed evidence."
    )


st.divider()

st.caption(
    "AgencyLoop is an educational MVP. It supports reflection and aggregate "
    "demonstration only. It is not a diagnostic tool, investigation system, "
    "employee record, or automated employment decision system."
)
