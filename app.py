from pathlib import Path
from tempfile import TemporaryDirectory
import streamlit as st
from src.config import (
    DOCUMENTS_DIR,
    OLLAMA_MODEL,
)
from src.embeddings import EmbeddingModel, contextual_text
from src.providers.ollama import OllamaProvider
from src.grounded import build_grounded_index, create_grounded_pipeline


st.set_page_config(
    page_title="Port Intelligence RAG",
    page_icon="⚓",
    layout="wide",
)



st.markdown("""
<style>
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"] {
        background-color: #eef2f7;
    }

    [data-testid="stSidebar"] h2 {
        color: #10243e;
        font-size: 1.25rem;
    }

    [data-testid="stSidebar"] h3 {
        color: #10243e;
        font-size: 1rem;
    }

    [data-testid="stSidebar"] .stButton button {
        border-radius: 8px;
        min-height: 40px;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        padding: 12px;
        border-radius: 10px;
        border: 1px solid #dce4ed;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
        color: #10243e;
    }

    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 14px;
    }

    [data-testid="stExpander"] {
        border: 1px solid #dce4ed;
        border-radius: 10px;
    }

    [data-testid="stExpander"] summary p {
        font-size: 13px;
    }

    [data-testid="stDeployButton"] {
        display: none;
    }

    .port-header {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        width: 100%;
        height: 3.5rem;
        box-sizing: border-box;
        background: #10243e;
        color: white;
        padding: 0 5rem 0 3.5rem;
        border-radius: 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 0;
        z-index: 99990;
        pointer-events: none;
    }

    .port-brand {
        font-size: 16px;
        font-weight: 600;
    }

    .port-private {
        color: #dbeafe;
        font-size: 12px;
    }

    .port-welcome {
        text-align: center;
        padding: 12vh 0 8vh;
    }

    .port-logo {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: #eaf0f6;
        width: 76px;
        height: 76px;
        border-radius: 20px;
        font-size: 38px;
    }

    .port-title {
        color: #10243e;
        font-size: clamp(1.8rem, 4vw, 2.8rem);
        font-weight: 700;
        margin-top: 18px;
    }

    .port-subtitle {
        color: #64748b;
        font-size: 16px;
        margin-top: 8px;
    }

    .block-container {
        padding-top: 5rem !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
        z-index: 99991 !important;
        pointer-events: none;
    }

    [data-testid="stHeader"] button {
        pointer-events: auto;
        color: white !important;
    }

    [data-testid="stHeader"] svg {
        fill: white;
        color: white;
    }

    [data-testid="stToolbar"] {
        pointer-events: auto;
    }

    .stAppDeployButton,
    [data-testid="stAppDeployButton"],
    [data-testid="stDeployButton"] {
        display: none !important;
    }

    [data-testid="stSidebarHeader"] {
        padding-top: 3.5rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #dce4ed;
    }

    .port-welcome {
        text-align: center;
        padding: 10vh 0 8vh;
    }


    /* Sidebar toggle styling */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"],
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"] {
        z-index: 99999 !important;
        pointer-events: auto !important;
        color: #ffffff !important;
        border-radius: 8px !important;
    }

    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="collapsedControl"] button,
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] button {
        background-color: #315575 !important;
        color: #ffffff !important;
        border-radius: 8px !important;
    }

    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="collapsedControl"] svg,
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="stSidebarCollapseButton"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
    }

    [data-testid="stSidebarCollapsedControl"] span,
    [data-testid="stExpandSidebarButton"] span,
    [data-testid="stSidebarCollapseButton"] span {
        color: #ffffff !important;
    }


    /* Compact answer details */

    [data-testid="stExpander"] {
        border-radius: 6px !important;
        margin-top: 0 !important;
        margin-bottom: 0 !important;
    }

    [data-testid="stExpander"] summary {
        min-height: 26px !important;
        padding: 4px 8px !important;
    }

    [data-testid="stExpander"] summary p {
        font-size: 11px !important;
        font-weight: 400 !important;
        color: #64748b !important;
        line-height: 1.3 !important;
    }

    [data-testid="stExpander"] summary svg {
        width: 13px !important;
        height: 13px !important;
    }

    [data-testid="stExpanderDetails"] {
        padding: 8px 10px !important;
    }

    [data-testid="stExpander"]
    [data-testid="stCaptionContainer"] p {
        font-size: 11px !important;
        line-height: 1.4 !important;
    }

    [data-testid="stExpander"]
    [data-testid="stText"] {
        font-size: 12px !important;
        white-space: pre-wrap !important;
        overflow-wrap: anywhere !important;
    }

    [data-testid="stExpander"] pre {
        font-size: 12px !important;
        white-space: pre-wrap !important;
        overflow-wrap: anywhere !important;
    }

    [data-testid="stExpander"] hr {
        margin: 6px 0 !important;
        opacity: 0.35;
    }

    [data-testid="stChatMessage"]
    [data-testid="stVerticalBlock"] {
        gap: 0.4rem !important;
    }

</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_embedding_model():
    return EmbeddingModel()


def build_index(paths, model):
    return build_grounded_index(paths, model)


def index_uploaded_files(files, model):
    with TemporaryDirectory() as directory:
        paths = []
        names = set()

        for file in files:
            name = Path(file.name).name

            if name in names:
                raise ValueError(f"Duplicate filename: {name}")

            names.add(name)

            path = Path(directory) / name
            path.write_bytes(file.getvalue())
            paths.append(path)

        return build_index(paths, model)


def display_result(result):
    st.markdown(result["answer"])

    if result["abstained"]:
        st.info("Insufficient documentary information")

    elif not result["sources"]:
        st.caption("No citations provided by the model.")

    if result["sources"] and not result["abstained"]:
        count = len(result["sources"])

        with st.expander(
            f"Cited sources ({count})",
            expanded=False,
        ):
            for source in result["sources"]:
                display_source(source)

    with st.expander(
        "Technical details",
        expanded=False,
    ):
        st.caption(
            f"Retrieval: {result['retrieval_time']:.2f}s"
            f"  |  Generation: {result['generation_time']:.2f}s"
            f"  |  Total: {result['latency']:.2f}s"
        )

        count = len(result["retrieved_sources"])
        st.caption(f"Retrieved passages ({count})")

        for source in result["retrieved_sources"]:
            display_source(source, technical=True)



def display_source(source, technical=False):
    st.caption(
        f"[{source['id']}] {source['source']}"
    )

    metadata = []

    if source["page"] is not None:
        metadata.append(f"Page {source['page']}")

    if technical:
        metadata.append(
            f"Retrieval score: {source['score']:.4f}"
        )

    if metadata:
        st.caption(" | ".join(metadata))

    st.text(source["text"])
    st.divider()



st.markdown("""
<div class="port-header">
    <span class="port-brand">⚓ Port Intelligence</span>
    <span class="port-private">Local workspace</span>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading embedding model..."):
    model = get_embedding_model()


if "messages" not in st.session_state:
    st.session_state.messages = []

if "store" not in st.session_state:
    st.session_state.store = None

if "documents" not in st.session_state:
    st.session_state.documents = []


with st.sidebar:
    st.header("Knowledge base")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if st.button(
        "Build index",
        disabled=not uploaded_files,
        use_container_width=True,
    ):
        try:
            with st.spinner("Indexing documents..."):
                store = index_uploaded_files(
                    uploaded_files,
                    model,
                )

                st.session_state.store = store

                st.session_state.documents = [
                    file.name for file in uploaded_files
                ]

                st.session_state.messages = []

            st.success("Index built successfully.")

        except Exception as error:
            st.error(f"Indexing failed: {error}")

    if st.button(
        "Load demo corpus",
        use_container_width=True,
    ):
        try:
            paths = sorted([
                path for path in DOCUMENTS_DIR.iterdir()
                if path.suffix.lower() in [".pdf", ".txt"]
                and path.is_file()
            ])

            with st.spinner("Indexing demo corpus..."):
                store = build_index(paths, model)

                st.session_state.store = store

                st.session_state.documents = [
                    path.name for path in paths
                ]

                st.session_state.messages = []

            st.success("Demo corpus loaded.")

        except Exception as error:
            st.error(f"Indexing failed: {error}")

    st.divider()
    st.subheader("Documents")

    if st.session_state.documents:
        for name in st.session_state.documents:
            st.text(name)
    else:
        st.caption("No documents loaded")

    st.divider()

    if st.button(
        "New conversation",
        use_container_width=True,
    ):
        st.session_state.messages = []


welcome_placeholder = st.empty()

if not st.session_state.messages:
    welcome_placeholder.markdown("""
    <div class="port-welcome">
        <div class="port-logo">⚓</div>
        <div class="port-title">Port Intelligence RAG</div>
        <div class="port-subtitle">
            Your intelligent document assistant
        </div>
    </div>
    """, unsafe_allow_html=True)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])

        else:
            display_result(message["result"])


ready = st.session_state.store is not None

question = st.chat_input(
    (
        "Ask a question about your documents..."
        if ready else
        "Upload documents or load the demo corpus first"
    ),
    disabled=not ready,
)


if question and question.strip():
    welcome_placeholder.empty()

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            provider = OllamaProvider()
            model_name = OLLAMA_MODEL


            rag = create_grounded_pipeline(st.session_state.store, provider)

            with st.spinner("Searching documents..."):
                result = rag.ask(question)

            display_result(result)

            st.session_state.messages.append({
                "role": "assistant",
                "model": model_name,
                "result": result,
            })

        except Exception as error:
            st.error(f"Generation failed: {error}")