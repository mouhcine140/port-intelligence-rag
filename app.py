from pathlib import Path
from tempfile import TemporaryDirectory
import streamlit as st
from src.config import (
    DOCUMENTS_DIR,
    OLLAMA_MODEL,
    ANTHROPIC_MODEL,
    ANTHROPIC_API_KEY,
    DEFAULT_PROVIDER,
)
from src.document_loader import load_document
from src.chunker import TextChunker
from src.embeddings import EmbeddingModel, contextual_text
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.rag_pipeline import RAGPipeline
from src.providers.ollama import OllamaProvider
from src.providers.claude import ClaudeProvider


st.set_page_config(
    page_title="Port Intelligence RAG",
    page_icon="⚓",
    layout="wide",
)



st.markdown(
    """
    <style>
        div[data-testid="stExpander"] summary {
            min-height: 28px;
            padding: 4px 10px;
        }

        div[data-testid="stExpander"] summary p {
            font-size: 12px;
            color: #64748b;
        }

        div[data-testid="stExpander"] {
            margin-bottom: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def get_embedding_model():
    return EmbeddingModel()


def build_index(paths, model):
    pages = []

    for path in paths:
        pages.extend(load_document(path))

    chunker = TextChunker(model.tokenizer)
    chunks = chunker.split_documents(pages)

    if not chunks:
        raise ValueError("No text found in the documents")

    vectors = model.encode([contextual_text(c) for c in chunks])

    store = VectorStore()
    store.build(chunks, vectors)

    return store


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

    st.caption(
        f"Retrieval: {result['retrieval_time']:.2f}s"
        f"  |  Generation: {result['generation_time']:.2f}s"
        f"  |  Total: {result['latency']:.2f}s"
    )

    if result["abstained"]:
        st.info("Insufficient documentary information")

    elif not result["sources"]:
        st.warning("The model did not provide citations.")

    col1, col2 = st.columns(2)

    with col1:
        if result["sources"]:
            count = len(result["sources"])

            with st.expander(
                f"Cited sources ({count})",
                expanded=False,
            ):
                for source in result["sources"]:
                    display_source(source)

    with col2:
        if result["retrieved_sources"]:
            count = len(result["retrieved_sources"])

            with st.expander(
                f"Retrieved passages ({count})",
                expanded=False,
            ):
                for source in result["retrieved_sources"]:
                    display_source(source)


def display_source(source):
    st.markdown(
        f"**[{source['id']}] {source['source']}**"
    )

    if source["page"] is not None:
        st.caption(f"Page: {source['page']}")

    st.caption(
        f"Similarity score: {source['score']:.4f}"
    )

    st.text(source["text"])
    st.divider()


st.markdown(
    """
    <div style="text-align: center; padding: 15px 0 25px;">
        <h1 style="margin-bottom: 5px; padding-bottom: 0;">
            ⚓ Port Intelligence RAG
        </h1>
        <p style="font-size: 14px; color: #64748b;">
            Intelligent document assistant — Local and Cloud
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner("Loading embedding model..."):
    model = get_embedding_model()


if "messages" not in st.session_state:
    st.session_state.messages = []

if "store" not in st.session_state:
    st.session_state.store = None

if "documents" not in st.session_state:
    st.session_state.documents = []


with st.sidebar:
    st.header("Configuration")

    provider_name = st.selectbox(
        "Generation model",
        ["ollama", "claude"],
        index=1 if DEFAULT_PROVIDER == "claude" else 0,
        format_func=lambda name: (
            f"Local — {OLLAMA_MODEL}"
            if name == "ollama"
            else f"Cloud — {ANTHROPIC_MODEL}"
        ),
    )

    cloud_allowed = False

    if provider_name == "ollama":
        st.success("Local processing")

    else:
        st.info("Cloud processing")

        if not ANTHROPIC_API_KEY:
            st.warning("Anthropic API key is missing.")

        cloud_allowed = st.checkbox(
            "Allow sending retrieved passages "
            "and questions to Anthropic"
        )

    st.divider()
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
    st.subheader("Indexed documents")

    for name in st.session_state.documents:
        st.text(name)

    if st.session_state.store is not None:
        st.metric(
            "Indexed chunks",
            len(st.session_state.store.chunks),
        )

    if st.button(
        "Clear conversation",
        use_container_width=True,
    ):
        st.session_state.messages = []


if st.session_state.store is None:
    st.info(
        "Upload documents or load the demo corpus "
        "to start asking questions."
    )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])

        else:
            st.caption(message["model"])
            display_result(message["result"])


ready = st.session_state.store is not None

if provider_name == "claude":
    ready = (
        ready
        and bool(ANTHROPIC_API_KEY)
        and bool(ANTHROPIC_MODEL)
        and cloud_allowed
    )


question = st.chat_input(
    "Ask a question about your documents...",
    disabled=not ready,
)


if question and question.strip():

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            if provider_name == "ollama":
                provider = OllamaProvider()
                model_name = OLLAMA_MODEL

            else:
                provider = ClaudeProvider()
                model_name = ANTHROPIC_MODEL

            retriever = Retriever(
                model,
                st.session_state.store,
            )

            rag = RAGPipeline(retriever, provider)

            with st.spinner("Searching documents..."):
                result = rag.ask(question)

            st.caption(model_name)
            display_result(result)

            st.session_state.messages.append({
                "role": "assistant",
                "model": model_name,
                "result": result,
            })

        except Exception as error:
            st.error(f"Generation failed: {error}")