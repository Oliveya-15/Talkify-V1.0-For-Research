import os
import base64
import tempfile
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

from htmlTemplates import css, bot_template, user_template


# ---- research pipeline (this project's addition -- see src/) ----
from src.pdf_processing.extract import extract_document
from src.cleaning.boilerplate import clean_document, raw_pages_text, detect_boilerplate, CleaningConfig
from src.chunking.chunk import chunk_pages
from src.retrieval.tfidf_index import build_tfidf_index


def get_base64(file_path):
    with open(file_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()


logo_img = get_base64("logo.png")


# =====================================================================
# ORIGINAL TALKIFY CHAT MODE -- UNCHANGED from Talkify-Deployed/app.py
# =====================================================================

def get_pdf_documents(pdf_docs):
    """Extract text page-by-page from uploaded PDFs, keeping track of which
    file and page each block of text came from."""
    pages = []
    for pdf in pdf_docs:
        source_name = getattr(pdf, "name", "uploaded.pdf")
        pdf_reader = PdfReader(pdf)
        for page_num, page in enumerate(pdf_reader.pages, start=1):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                pages.append({
                    "text": page_text,
                    "source": source_name,
                    "page": page_num
                })
    return pages


def get_text_chunks(pages):
    """Split each page's text into overlapping, structure-aware chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    documents = []
    for page in pages:
        page_chunks = splitter.split_text(page["text"])
        for chunk in page_chunks:
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": page["source"], "page": page["page"]}
                )
            )
    return documents


def get_vectorstore(documents):
    """Create a FAISS vector store from Document chunks using HuggingFace embeddings."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    vectorstore = FAISS.from_documents(documents=documents, embedding=embeddings)
    return vectorstore


def get_conversation_chain(vectorstore):
    """Build a conversational retrieval chain with memory."""
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    memory = ConversationBufferMemory(
        memory_key='chat_history',
        return_messages=True,
        output_key='answer'
    )
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory,
        return_source_documents=True
    )
    return conversation_chain


def clean_response(text):
    """Clean Markdown formatting from AI responses for a professional display."""
    # Remove bold and italic Markdown markers
    text = text.replace("**", "")
    text = text.replace("__", "")

    # Remove Markdown headings
    text = text.replace("### ", "")
    text = text.replace("## ", "")
    text = text.replace("# ", "")

    # Convert Markdown bullet points to professional bullet points
    lines = []
    for line in text.splitlines():
        line = line.strip()

        if line.startswith("* "):
            line = "• " + line[2:]
        elif line.startswith("- "):
            line = "• " + line[2:]

        lines.append(line)

    return "\n".join(lines).strip()


def handle_userinput(user_question):
    """Process user's question and update the chat history."""
    if st.session_state.conversation is None:
        st.warning("Please upload and process PDFs first.")
        return

    response = st.session_state.conversation.invoke({'question': user_question})
    st.session_state.chat_history = response['chat_history']
    st.session_state.last_sources = response.get('source_documents', [])

    for i, message in enumerate(st.session_state.chat_history):
        if i % 2 == 0:
            st.write(
                user_template.replace("{{MSG}}", message.content),
                unsafe_allow_html=True
            )
        else:
            cleaned_message = clean_response(message.content)

            st.write(
                bot_template.replace("{{MSG}}", cleaned_message),
                unsafe_allow_html=True
            )

    if st.session_state.last_sources:
        with st.expander("📎 Sources for this answer"):
            seen = set()
            for doc in st.session_state.last_sources:
                source = doc.metadata.get("source", "unknown file")
                page = doc.metadata.get("page", "?")
                key = (source, page)
                if key not in seen:
                    seen.add(key)
                    st.caption(f"**{source}** — page {page}")


def render_chat_mode():
    user_question = st.text_input("Ask a question about your documents:")

    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("📄 Your Documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'",
            accept_multiple_files=True,
            type="pdf"
        )

        if st.button("Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF.")
                return

            with st.spinner("Processing..."):
                pdf_pages = get_pdf_documents(pdf_docs)
                if not pdf_pages:
                    st.error("Couldn't extract any text from those PDFs. They may be scanned images without a text layer.")
                    return
                text_chunks = get_text_chunks(pdf_pages)
                vectorstore = get_vectorstore(text_chunks)
                st.session_state.conversation = get_conversation_chain(vectorstore)

            st.success("✅ Done! Ask a question above.")

        st.markdown("""
        <div class="how-it-works">
            <h3>🚀 How it Works</h3>
            <ol>
                <li><strong>Upload</strong> one or more PDF documents using the file uploader above.</li>
                <li><strong>Process</strong> the files by clicking the <em>Process</em> button – this extracts and indexes the text.</li>
                <li><strong>Ask questions</strong> in the main chat – the AI will answer based on your documents.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)


# =====================================================================
# NEW: RESEARCH MODE -- baseline vs. cleaned pipeline comparison
# =====================================================================

def render_research_mode():
    st.markdown(
        "Upload a PDF, then compare the **Baseline** pipeline (raw extraction, "
        "no cleaning) against the **Cleaned** pipeline (header/footer/boilerplate "
        "removed before chunking). This is the exact comparison the accompanying "
        "research paper evaluates on a 14-document benchmark."
    )

    col_upload, col_config = st.columns([2, 1])
    with col_upload:
        research_pdf = st.file_uploader("Upload a PDF for research mode", type="pdf", key="research_pdf")
    with col_config:
        threshold = st.slider("Repetition threshold", 0.1, 0.9, 0.5, 0.05,
                               help="A header/footer-band line must repeat on at least this fraction of pages to be flagged as boilerplate.")
        header_band = st.slider("Header band (top % of page)", 0.0, 0.3, 0.12, 0.01)
        footer_band = st.slider("Footer band (bottom % of page)", 0.0, 0.3, 0.10, 0.01)

    if research_pdf is None:
        st.info("Upload a PDF above to begin. Try a multi-page report, standard, or paper with a repeating header/footer.")
        return

    if st.button("Analyze document", key="research_analyze"):
        with st.spinner("Extracting and analyzing..."):
            # Cross-platform temp file. tempfile.NamedTemporaryFile resolves to
            # whatever the OS actually uses for temp storage (%TEMP%/%TMP% on
            # Windows, /tmp on Linux/macOS) instead of a hardcoded POSIX path
            # that silently fails on Windows (this was the bug: "/tmp/<name>"
            # doesn't exist there, and open() never creates missing dirs).
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(research_pdf.getbuffer())
                    tmp_path = tmp_file.name
                # The file handle above is closed once the `with` block exits,
                # which matters on Windows: a second reader (pdfplumber, inside
                # extract_document) generally can't open a file that this process
                # still holds open, so we always close our own handle first and
                # only then hand the path to the pipeline.

                config = CleaningConfig(header_band=header_band, footer_band=footer_band,
                                         repetition_threshold=threshold)
                doc = extract_document(tmp_path, source_name=research_pdf.name)
                cleaned_pages, report, removed_stats = clean_document(doc, config)
                raw_pages = raw_pages_text(doc)

                baseline_chunks = chunk_pages(raw_pages, research_pdf.name)
                cleaned_chunks = chunk_pages(cleaned_pages, research_pdf.name)

                st.session_state.research_state = dict(
                    doc=doc, report=report, removed_stats=removed_stats,
                    baseline_chunks=baseline_chunks, cleaned_chunks=cleaned_chunks,
                    filename=research_pdf.name,
                )
            finally:
                # extract_document() fully reads the PDF into the ExtractedDocument
                # object (pdfplumber's own file handle is closed inside it), so it's
                # safe to remove the temp file here regardless of success/failure.
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass  # non-fatal -- the OS will eventually clean its temp dir

    rs = st.session_state.get("research_state")
    if not rs or rs["filename"] != research_pdf.name:
        return

    doc, report = rs["doc"], rs["report"]
    total_removed = sum(r for r, _ in rs["removed_stats"].values())
    total_orig = sum(o for _, o in rs["removed_stats"].values())
    pct_removed = 100 * total_removed / total_orig if total_orig else 0.0

    st.subheader("📊 Document overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pages", doc.num_pages)
    m2.metric("Boilerplate signatures found", len(report.signatures))
    m3.metric("Characters removed", f"{pct_removed:.2f}%")
    m4.metric("Chunks (baseline / cleaned)", f"{len(rs['baseline_chunks'])} / {len(rs['cleaned_chunks'])}")

    if report.signatures:
        st.subheader("🔍 Detected header/footer boilerplate")
        for sig in report.signatures:
            frac, example, pages_hit = report.details[sig]
            st.markdown(f"- \"**{example}**\" — repeats on {len(pages_hit)}/{doc.num_pages} pages ({frac:.0%})")
    else:
        st.info("No boilerplate lines crossed the repetition threshold for this document at the current settings. Try lowering the threshold.")

    st.subheader("❓ Ask a question and compare retrieval")
    question = st.text_input("Question about this document:", key="research_question")
    if question:
        baseline_index = build_tfidf_index(rs["baseline_chunks"])
        cleaned_index = build_tfidf_index(rs["cleaned_chunks"])
        baseline_results = baseline_index.search(question, k=3)
        cleaned_results = cleaned_index.search(question, k=3)

        col_b, col_c = st.columns(2)
        with col_b:
            st.markdown("**Baseline (no cleaning)**")
            for chunk, score in baseline_results:
                st.markdown(f"`page {chunk.page}` · score {score:.3f}")
                st.text(chunk.text[:300])
                st.markdown("---")
        with col_c:
            st.markdown("**Cleaned**")
            for chunk, score in cleaned_results:
                st.markdown(f"`page {chunk.page}` · score {score:.3f}")
                st.text(chunk.text[:300])
                st.markdown("---")


# =====================================================================
# MAIN
# =====================================================================

def main():
    load_dotenv()

    st.set_page_config(
        page_title="Talkify – Chat with your PDFs",
        page_icon="logo.png",
        layout="wide"
    )

    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []
    if "research_state" not in st.session_state:
        st.session_state.research_state = None

    st.markdown(
        f"""
        <div class="title-container">
            <img src="data:image/png;base64,{logo_img}" width="60">
            <h1>Talkify</h1>
        </div>
        <p class="subtitle">Chat intelligently with your documents – upload, process & ask anything.</p>
        """,
        unsafe_allow_html=True
    )

    mode = st.radio("Mode", ["💬 Chat", "🔬 Research: boilerplate cleaning"], horizontal=True, label_visibility="collapsed")

    if mode == "💬 Chat":
        render_chat_mode()
    else:
        render_research_mode()


if __name__ == '__main__':
    main()