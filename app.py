"""
ClimateScope AI — NASA-powered climate monitoring dashboard
Run locally: streamlit run app.py

Data notes:
- NASA POWER provides daily meteorological and solar variables. It is not a
  minute-by-minute satellite feed; availability/latency depends on parameter.
- NASA EONET provides near-real-time metadata for selected natural events.
- NASA GIBS provides satellite imagery tiles/images, generally with product-
  specific acquisition and publication latency.
- This application is an educational monitoring and decision-support tool,
  not an official climate attribution or emergency-warning system.
"""

from __future__ import annotations

import json
import os
import re
import textwrap
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_NAME = "ClimateScope AI"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_EONET_URL = "https://eonet.gsfc.nasa.gov/api/v3/events"
NASA_GIBS_WMS_URL = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
REQUEST_TIMEOUT = 35

st.set_page_config(page_title=APP_NAME, page_icon="🌍", layout="wide")

# ---------------------------------------------------------------------------
# Knowledge base: concise, curated background context used by RAG and CAG.
# Keep claims general and link users to authoritative sources for decisions.
# ---------------------------------------------------------------------------
KNOWLEDGE_DOCS = [
    {
        "title": "Climate versus weather",
        "text": (
            "Weather describes atmospheric conditions over short periods. "
            "Climate describes statistics and patterns over longer periods, "
            "commonly assessed over multi-decadal baselines. A hot day alone "
            "does not establish a climate trend. Trend analysis requires "
            "consistent observations, quality control, adequate time coverage, "
            "and an appropriate baseline."
        ),
        "source": "NASA Climate — https://climate.nasa.gov/",
    },
    {
        "title": "Temperature indicators",
        "text": (
            "Near-surface air temperature is one indicator of climate conditions. "
            "Daily values fluctuate naturally. For climate monitoring, compare "
            "monthly or annual aggregates with a stated baseline and examine "
            "multi-year trends. Local station coverage, elevation, urbanization, "
            "and dataset changes can affect interpretation."
        ),
        "source": "NASA POWER — https://power.larc.nasa.gov/",
    },
    {
        "title": "Precipitation and drought",
        "text": (
            "Precipitation is spatially variable and highly seasonal. A dry spell "
            "is not automatically a drought. Drought assessment often combines "
            "precipitation anomalies, soil moisture, streamflow, vegetation "
            "condition, and local impacts. Compare observations with the same "
            "season in a suitable historical reference period."
        ),
        "source": "NASA Earthdata — https://www.earthdata.nasa.gov/",
    },
    {
        "title": "Wildfire and vegetation monitoring",
        "text": (
            "Satellite observations can help identify active fire detections, "
            "burned areas, vegetation condition, and smoke-related indicators. "
            "A satellite fire detection is not a complete fire perimeter and "
            "may be affected by clouds, overpass timing, resolution, and false "
            "detections. Confirm important information with local authorities."
        ),
        "source": "NASA FIRMS — https://firms.modaps.eosdis.nasa.gov/",
    },
    {
        "title": "Floods and severe weather",
        "text": (
            "Flood risk depends on rainfall intensity and duration, soil "
            "saturation, river conditions, terrain, drainage, land use, and "
            "exposure. Satellite event feeds provide situational context but "
            "should not replace official forecasts, river gauges, or emergency "
            "alerts."
        ),
        "source": "NASA EONET — https://eonet.gsfc.nasa.gov/",
    },
    {
        "title": "Satellite data limitations",
        "text": (
            "Satellite and Earth-observation products differ in spatial "
            "resolution, temporal frequency, processing latency, uncertainty, "
            "and measured quantity. Some products are observations; others "
            "combine observations with models. Always display the source, "
            "variable, units, date range, and known limitations."
        ),
        "source": "NASA Earthdata — https://www.earthdata.nasa.gov/",
    },
    {
        "title": "Climate adaptation",
        "text": (
            "Climate adaptation reduces vulnerability to observed or expected "
            "climate impacts. Examples include heat action plans, urban shade, "
            "water conservation, flood-resilient infrastructure, ecosystem "
            "restoration, and climate-informed agriculture. Priorities should "
            "be based on local evidence, community needs, equity, and "
            "professional risk assessments."
        ),
        "source": "UN IPCC — https://www.ipcc.ch/",
    },
    {
        "title": "Climate attribution",
        "text": (
            "Attributing a specific event or local trend to human-caused climate "
            "change requires formal methods, observations, model ensembles, "
            "and uncertainty analysis. A dashboard showing recent weather or "
            "one satellite image cannot establish causation by itself."
        ),
        "source": "IPCC — https://www.ipcc.ch/",
    },
]

# CAG: the stable reference pack is prepared once and reused as cached context.
@st.cache_resource
def get_cag_context() -> str:
    return "\n\n".join(
        f"{d['title']}: {d['text']} Source: {d['source']}" for d in KNOWLEDGE_DOCS
    )


# RAG: lightweight local TF-IDF retrieval over the curated knowledge base.
@st.cache_resource
def get_retriever():
    corpus = [f"{d['title']}. {d['text']}" for d in KNOWLEDGE_DOCS]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix


def retrieve_knowledge(question: str, top_k: int = 3) -> list[dict[str, Any]]:
    vectorizer, matrix = get_retriever()
    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, matrix).ravel()
    indices = np.argsort(scores)[::-1][:top_k]
    return [
        {**KNOWLEDGE_DOCS[i], "score": float(scores[i])}
        for i in indices
        if scores[i] > 0
    ]


# KAG: a small explicit concept graph adds connected concepts to retrieved context.
KNOWLEDGE_GRAPH = {
    "temperature": ["heat risk", "urban heat island", "climate baseline"],
    "precipitation": ["drought", "flood risk", "water availability"],
    "wildfire": ["vegetation stress", "drought", "air quality"],
    "flood": ["precipitation", "soil moisture", "exposure"],
    "climate": ["adaptation", "mitigation", "long-term trend", "uncertainty"],
    "satellite": ["remote sensing", "spatial resolution", "temporal coverage"],
    "drought": ["precipitation anomaly", "soil moisture", "agriculture"],
}


def knowledge_graph_context(question: str) -> list[str]:
    q = question.lower()
    related = []
    for concept, neighbors in KNOWLEDGE_GRAPH.items():
        if concept in q:
            related.extend([f"{concept} → {n}" for n in neighbors])
    return list(dict.fromkeys(related))[:10]


def safe_float(value: Any):
    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_power(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {
        "parameters": "T2M,PRECTOTCORR,RH2M,WS10M,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    response = requests.get(NASA_POWER_URL, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    parameter_data = payload.get("properties", {}).get("parameter", {})
    if not parameter_data:
        raise ValueError("NASA POWER returned no parameter data for this location/date range.")

    frames = []
    for key, values in parameter_data.items():
        series = pd.Series(values, name=key)
        frames.append(series)
    df = pd.concat(frames, axis=1).reset_index(names="date")
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    for col in df.columns:
        if col != "date":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace(-999, np.nan).dropna(subset=["date"]).sort_values("date")
    return df


@st.cache_data(ttl=900, show_spinner=False)
def fetch_eonet_events(limit: int = 100) -> list[dict[str, Any]]:
    response = requests.get(
        NASA_EONET_URL,
        params={"status": "open", "limit": limit},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json().get("events", [])


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_gibs_image(image_date: date) -> bytes:
    # True-colour MODIS Terra imagery. The selected layer may not be available
    # for every date; the UI handles this gracefully.
    params = {
        "SERVICE": "WMS",
        "REQUEST": "GetMap",
        "VERSION": "1.3.0",
        "LAYERS": "MODIS_Terra_CorrectedReflectance_TrueColor",
        "STYLES": "",
        "FORMAT": "image/jpeg",
        "TRANSPARENT": "FALSE",
        "HEIGHT": "512",
        "WIDTH": "1024",
        "CRS": "EPSG:4326",
        "BBOX": "-90,-180,90,180",
        "TIME": image_date.isoformat(),
    }
    response = requests.get(NASA_GIBS_WMS_URL, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    if "image" not in response.headers.get("content-type", "").lower():
        raise ValueError("NASA GIBS did not return an image for this date.")
    return response.content


# ---------------------------------------------------------------------------
# Agent team: specialist agents produce evidence-backed intermediate outputs.
# The coordinator combines them; the LLM is optional and never fabricates data.
# ---------------------------------------------------------------------------
class ClimateDataAgent:
    name = "Climate Data Agent"

    def run(self, df: pd.DataFrame) -> str:
        if df.empty:
            return "No climate observations were returned."
        lines = [f"Records retrieved: {len(df)} daily observations."]
        for col, label, unit in [
            ("T2M", "Mean air temperature", "°C"),
            ("PRECTOTCORR", "Corrected precipitation", "mm/day"),
            ("RH2M", "Relative humidity", "%"),
            ("WS10M", "Wind speed at 10 m", "m/s"),
        ]:
            if col in df and df[col].notna().any():
                lines.append(
                    f"{label}: mean {df[col].mean():.2f} {unit}; "
                    f"minimum {df[col].min():.2f}; maximum {df[col].max():.2f}."
                )
        if "T2M" in df and len(df) >= 14:
            first = df["T2M"].head(max(3, len(df) // 5)).mean()
            last = df["T2M"].tail(max(3, len(df) // 5)).mean()
            lines.append(
                f"Early-versus-late period temperature difference: {last-first:+.2f} °C "
                "(descriptive comparison, not a climate trend or attribution)."
            )
        return "\n".join(lines)


class EventMonitoringAgent:
    name = "Event Monitoring Agent"

    def run(self, events: list[dict[str, Any]]) -> str:
        if not events:
            return "NASA EONET currently returned no open events."
        categories = {}
        for event in events:
            for cat in event.get("categories", []):
                label = cat.get("title", "Other")
                categories[label] = categories.get(label, 0) + 1
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(categories.items()))
        return f"Open EONET events retrieved: {len(events)}. Categories: {summary}."


class ResearchAgent:
    name = "Research / RAG Agent"

    def run(self, question: str) -> tuple[str, list[dict[str, Any]], list[str]]:
        docs = retrieve_knowledge(question)
        graph = knowledge_graph_context(question)
        evidence = "\n".join(
            f"- {d['title']}: {d['text']} (relevance {d['score']:.2f})"
            for d in docs
        ) or "No close knowledge-base match; use the authoritative references below."
        graph_text = "\n".join(f"- {item}" for item in graph) or "- No direct graph match."
        return evidence, docs, graph


class RiskAssessmentAgent:
    name = "Climate Risk Agent"

    def run(self, df: pd.DataFrame, events: list[dict[str, Any]]) -> str:
        notes = []
        if "T2M" in df and df["T2M"].notna().any():
            latest = df.dropna(subset=["T2M"]).iloc[-1]
            notes.append(
                f"Latest available daily T2M value: {latest['T2M']:.1f} °C "
                f"on {latest['date'].date()}."
            )
        if "PRECTOTCORR" in df and df["PRECTOTCORR"].notna().any():
            recent = df["PRECTOTCORR"].tail(7).mean()
            notes.append(f"Mean precipitation over the last 7 returned days: {recent:.2f} mm/day.")
        notes.append(
            f"{len(events)} open global EONET event records were retrieved; "
            "these are not a local hazard forecast."
        )
        notes.append(
            "Risk cannot be rated reliably from this dataset alone. Add local "
            "exposure, vulnerability, thresholds, and validated hazard data."
        )
        return "\n".join(notes)


def generate_ai_response(prompt: str, context: str) -> tuple[str, str]:
    api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    if not api_key:
        return (
            "AI narrative is in evidence-only mode because no OpenAI API key is configured. "
            "The specialist-agent findings and retrieved references below are still available.",
            "No external LLM configured",
        )
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        result = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful climate-informatics research assistant. "
                        "Use only supplied evidence for claims about the selected location. "
                        "Separate observations from interpretation, state uncertainty, "
                        "never claim causal attribution from short-term data, and do not "
                        "invent measurements. Give practical, non-emergency monitoring "
                        "suggestions. If evidence is insufficient, say so."
                    ),
                },
                {"role": "user", "content": f"Question: {prompt}\n\nEvidence:\n{context}"},
            ],
        )
        return result.choices[0].message.content or "No narrative was generated.", "OpenAI"
    except Exception as exc:
        return (
            f"LLM request failed; use the evidence summary below. Technical detail: {exc}",
            "LLM fallback",
        )


def make_event_table(events: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for event in events:
        geometry = None
        if event.get("geometry"):
            geometry = event["geometry"][-1].get("coordinates")
        rows.append(
            {
                "Event": event.get("title", "Untitled"),
                "Category": ", ".join(c.get("title", "") for c in event.get("categories", [])),
                "Updated": event.get("geometry", [{}])[-1].get("date", "") if event.get("geometry") else "",
                "Coordinates": str(geometry) if geometry is not None else "Not supplied",
                "Source": event.get("sources", [{}])[0].get("url", "") if event.get("sources") else "",
                "URL": event.get("link", ""),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🌍 ClimateScope AI")
st.caption(
    "NASA Earth-observation data • RAG research assistant • CAG context cache • "
    "KAG concept graph • collaborative AI agents"
)

with st.sidebar:
    st.header("Monitoring area")
    location_name = st.text_input("Location label", "Rawalpindi, Pakistan")
    lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=33.5651, step=0.01, format="%.4f")
    lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=73.0169, step=0.01, format="%.4f")
    end_date = date.today() - timedelta(days=2)
    start_date = st.date_input("Start date", value=end_date - timedelta(days=90), max_value=end_date)
    selected_end = st.date_input("End date", value=end_date, max_value=date.today())
    st.caption("NASA POWER daily data may be delayed. The app defaults to a recent completed day.")
    load_button = st.button("Load / refresh NASA data", type="primary", use_container_width=True)
    st.divider()
    st.markdown("**Optional generative AI**")
    st.caption("Set `OPENAI_API_KEY` in Streamlit secrets or your environment to enable LLM-generated synthesis.")
    st.markdown("[NASA POWER API](https://power.larc.nasa.gov/) · [NASA EONET](https://eonet.gsfc.nasa.gov/) · [NASA GIBS](https://www.earthdata.nasa.gov/data/tools/gibs)")

if start_date > selected_end:
    st.error("Start date must be on or before end date.")
    st.stop()

if "climate_df" not in st.session_state:
    st.session_state.climate_df = None
if "events" not in st.session_state:
    st.session_state.events = None

if load_button or st.session_state.climate_df is None:
    with st.spinner("Connecting to NASA POWER and NASA EONET…"):
        try:
            st.session_state.climate_df = fetch_power(
                lat, lon, start_date.strftime("%Y%m%d"), selected_end.strftime("%Y%m%d")
            )
            st.session_state.events = fetch_eonet_events()
            st.session_state.data_error = None
        except Exception as exc:
            st.session_state.data_error = str(exc)

if st.session_state.get("data_error"):
    st.error(f"NASA data request failed: {st.session_state.data_error}")
    st.info("Check your internet connection, coordinates, date range, or try again later.")
    st.stop()

df = st.session_state.climate_df
events = st.session_state.events or []

st.subheader(f"Monitoring dashboard — {location_name}")
st.caption(f"Coordinates: {lat:.4f}, {lon:.4f} · Observation window: {start_date} to {selected_end}")

if df is None or df.empty:
    st.warning("No daily observations were returned for this selection.")
    st.stop()

latest = df.dropna(subset=["date"]).iloc[-1]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest T2M", f"{latest['T2M']:.1f} °C" if "T2M" in df and pd.notna(latest.get("T2M")) else "N/A")
m2.metric("Mean T2M", f"{df['T2M'].mean():.1f} °C" if "T2M" in df and df["T2M"].notna().any() else "N/A")
m3.metric("Mean daily precipitation", f"{df['PRECTOTCORR'].mean():.1f} mm" if "PRECTOTCORR" in df and df["PRECTOTCORR"].notna().any() else "N/A")
m4.metric("Open global EONET events", str(len(events)))

tab_dashboard, tab_events, tab_imagery, tab_assistant, tab_architecture = st.tabs(
    ["📈 Climate indicators", "🔥 Natural events", "🛰️ Satellite imagery", "🤖 AI research assistant", "🧩 AI architecture"]
)

with tab_dashboard:
    st.markdown("### Daily observations")
    variable_labels = {
        "T2M": "Near-surface air temperature (°C)",
        "PRECTOTCORR": "Corrected precipitation (mm/day)",
        "RH2M": "Relative humidity at 2 m (%)",
        "WS10M": "Wind speed at 10 m (m/s)",
        "ALLSKY_SFC_SW_DWN": "All-sky surface shortwave radiation (kWh/m²/day)",
    }
    available = [c for c in variable_labels if c in df.columns and df[c].notna().any()]
    selected_vars = st.multiselect(
        "Choose indicators", available, default=available[:2],
        format_func=lambda x: variable_labels[x],
    )
    if selected_vars:
        chart_df = df[["date"] + selected_vars].melt("date", var_name="Indicator", value_name="Value")
        chart_df["Indicator"] = chart_df["Indicator"].map(variable_labels)
        fig = px.line(chart_df, x="date", y="Value", color="Indicator", markers=False,
                      title="NASA POWER daily time series")
        fig.update_layout(legend_title_text="", xaxis_title="Date", yaxis_title="Value")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least one available indicator.")
    with st.expander("View / download daily data"):
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download observations as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="nasa_power_climate_observations.csv",
            mime="text/csv",
        )
    st.info(
        "Interpretation: daily weather variability is not the same as long-term climate change. "
        "Use consistent multi-year records and a documented baseline for trend assessment."
    )

with tab_events:
    st.markdown("### NASA EONET — open natural events")
    st.caption("Global event metadata. This is not a complete hazard inventory or local warning service.")
    event_df = make_event_table(events)
    if event_df.empty:
        st.info("No open events were returned.")
    else:
        st.dataframe(
            event_df.drop(columns=["URL"]),
            use_container_width=True,
            column_config={"Source": st.column_config.LinkColumn("Source")},
        )
        st.download_button(
            "Download event records",
            data=event_df.to_csv(index=False).encode("utf-8"),
            file_name="nasa_eonet_open_events.csv",
            mime="text/csv",
        )
        for event in events[:8]:
            with st.expander(event.get("title", "Natural event")):
                st.write("Categories:", ", ".join(c.get("title", "") for c in event.get("categories", [])))
                st.write(event.get("description") or "No description supplied by EONET.")
                if event.get("link"):
                    st.markdown(f"[Open event record]({event['link']})")

with tab_imagery:
    st.markdown("### NASA GIBS satellite imagery")
    imagery_date = st.date_input("Imagery date", value=date.today() - timedelta(days=3), max_value=date.today())
    if st.button("Load global MODIS true-colour image"):
        try:
            with st.spinner("Requesting NASA GIBS imagery…"):
                image_bytes = fetch_gibs_image(imagery_date)
            st.image(image_bytes, caption=f"NASA GIBS MODIS Terra true-colour imagery — {imagery_date}", use_container_width=True)
        except Exception as exc:
            st.warning(f"Imagery is unavailable for this date/product: {exc}")
            st.markdown("[Browse NASA Worldview](https://worldview.earthdata.nasa.gov/)")
    else:
        st.write("Choose a date and load imagery. Product availability depends on acquisition and processing latency.")
        st.markdown("[Open NASA Worldview](https://worldview.earthdata.nasa.gov/)")

with tab_assistant:
    st.markdown("### Ask the climate research assistant")
    question = st.text_area(
        "Ask about the selected area or the data",
        placeholder="Example: What do the recent temperature and rainfall observations suggest, and what should I monitor next?",
        height=100,
    )
    if st.button("Run multi-agent analysis", type="primary", key="run_agents"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            data_agent = ClimateDataAgent()
            event_agent = EventMonitoringAgent()
            research_agent = ResearchAgent()
            risk_agent = RiskAssessmentAgent()

            with st.spinner("Research, data, event, and risk agents are collaborating…"):
                data_summary = data_agent.run(df)
                event_summary = event_agent.run(events)
                research_summary, docs, graph_items = research_agent.run(question)
                risk_summary = risk_agent.run(df, events)
                cag_context = get_cag_context()
                graph_summary = "\n".join(f"- {x}" for x in graph_items) or "No direct graph links found."
                source_summary = "\n".join(f"- {d['title']}: {d['source']}" for d in docs)
                evidence_context = textwrap.dedent(f"""
                    Location: {location_name} ({lat}, {lon})
                    User question: {question}

                    CLIMATE DATA AGENT:
                    {data_summary}

                    EVENT MONITORING AGENT:
                    {event_summary}

                    CLIMATE RISK AGENT:
                    {risk_summary}

                    RAG RETRIEVED EVIDENCE:
                    {research_summary}

                    KAG RELATED CONCEPTS:
                    {graph_summary}

                    CAG CACHED REFERENCE CONTEXT:
                    {cag_context[:12000]}

                    RETRIEVED SOURCES:
                    {source_summary}
                """)
                narrative, model_name = generate_ai_response(question, evidence_context)

            st.session_state.agent_result = {
                "narrative": narrative,
                "model": model_name,
                "data": data_summary,
                "events": event_summary,
                "risk": risk_summary,
                "research": research_summary,
                "graph": graph_summary,
                "sources": docs,
            }

    result = st.session_state.get("agent_result")
    if result:
        st.markdown("#### Coordinated analysis")
        st.write(result["narrative"])
        st.caption(f"Generation mode: {result['model']}")
        with st.expander("Climate Data Agent"):
            st.write(result["data"])
        with st.expander("Event Monitoring Agent"):
            st.write(result["events"])
        with st.expander("Climate Risk Agent"):
            st.write(result["risk"])
        with st.expander("RAG evidence and KAG connections"):
            st.markdown("**Retrieved knowledge**")
            st.write(result["research"])
            st.markdown("**Knowledge graph links**")
            st.write(result["graph"])
        with st.expander("Sources used"):
            for doc in result["sources"]:
                st.markdown(f"- **{doc['title']}** — {doc['source']}")
        st.caption("AI-generated interpretation can be incomplete. Verify important findings with the cited primary sources and local experts.")

with tab_architecture:
    st.markdown("### How the application works")
    st.markdown("""
    1. **Data ingestion:** NASA POWER daily point data for temperature, precipitation,
       humidity, wind and solar radiation; NASA EONET open event metadata; NASA GIBS imagery.
    2. **RAG:** TF-IDF retrieval selects relevant passages from a small curated climate
       knowledge base and displays their source references.
    3. **CAG (cache-augmented generation):** stable reference material is assembled once
       and cached, then supplied as reusable context to reduce repeated preparation.
    4. **KAG (knowledge-augmented generation):** a lightweight concept graph connects
       concepts such as precipitation → drought/flood risk and temperature → heat risk.
    5. **Multi-agent workflow:** Climate Data Agent, Event Monitoring Agent, Research/RAG
       Agent and Climate Risk Agent produce separate evidence summaries.
    6. **Generative AI:** optional OpenAI model synthesizes the agent outputs. Without an
       API key, the app remains usable in evidence-only mode.
    """)
    st.markdown("### Production hardening before operational deployment")
    st.markdown("""
    - Add persistent storage, scheduled ingestion, retries, observability and API rate-limit handling.
    - Replace the demo TF-IDF corpus with reviewed documents, vector database retrieval,
      metadata filters, versioning and evaluation.
    - Expand the KAG graph using validated scientific ontologies and provenance.
    - Add user authentication, role-based access, secrets management and audit logs.
    - Validate units, quality flags, missing values, spatial resolution and product latency.
    - Add multi-year baselines, anomaly calculations, uncertainty intervals and peer-reviewed
      methods before publishing trend or risk claims.
    - Use official national meteorological and disaster-management agencies for warnings.
    """)
    st.markdown("### Primary data and science references")
    st.markdown("""
    - [NASA POWER API](https://power.larc.nasa.gov/docs/)
    - [NASA EONET API](https://eonet.gsfc.nasa.gov/docs/v3)
    - [NASA GIBS](https://www.earthdata.nasa.gov/data/tools/gibs)
    - [NASA Earthdata](https://www.earthdata.nasa.gov/)
    - [NASA Climate](https://climate.nasa.gov/)
    - [IPCC reports](https://www.ipcc.ch/reports/)
    """)

st.divider()
st.caption(
    "ClimateScope AI is a prototype for research and education. It does not provide "
    "official forecasts, emergency alerts, or scientific attribution of individual events."
)
