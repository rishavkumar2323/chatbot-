import re
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

st.set_page_config(page_title="Z1 Super App Assistant", page_icon="🤖")
st.title("Z1 Super App — RAG Assistant")

# ---------------------------------------------------------------------------
# 1. Upload your dataset
# (Notebook cell used google.colab files.upload(); Streamlit equivalent
# is a file_uploader widget.)
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader("Upload your dataset (PDF)", type=["pdf"])

# ---------------------------------------------------------------------------
# 10. LLM call — "No hardcoded key — you'll be prompted to paste it at
# runtime" (notebook used getpass; Streamlit equivalent is a password field)
# ---------------------------------------------------------------------------
groq_api_key = st.text_input("Enter your Groq API key", type="password")

if uploaded_file is not None and groq_api_key:

    # Save the uploaded PDF to disk so PyPDFLoader (same loader as the
    # notebook) can read it from a path.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    @st.cache_resource(show_spinner="Loading dataset and building vector store...")
    def build_vectorstore(pdf_path):
        # -------------------------------------------------------------
        # 2. Load the PDF
        # -------------------------------------------------------------
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # -------------------------------------------------------------
        # 3. Section-aware chunking
        # -------------------------------------------------------------
        # Join all pages into one string so a section split across two PDF
        # pages isn't lost
        full_text = "\n".join([doc.page_content for doc in documents])

        # Split on every "Mini-App:" heading. (?=...) is a lookahead, so the
        # heading itself stays attached to the section that follows it.
        raw_sections = re.split(r'(?=Mini-App:)', full_text)
        raw_sections = [s.strip() for s in raw_sections if s.strip()]

        # chunk_size increased from 800 -> 2000: most sections in this
        # dataset are 1,500-4,000 characters, so 2000 keeps whole bullet
        # lists (Core Features, Stakeholder Benefits) together in a single
        # chunk far more often.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=300
        )

        NAME_PATTERN = re.compile(r'Mini-App:\s*\n?\s*"([^"\n]+)"')

        split_docs = []
        skipped = 0
        for section in raw_sections:
            match = NAME_PATTERN.search(section)
            if not match:
                # Section doesn't have a clean "Mini-App: "Name"" heading —
                # skip rather than silently mislabel it with the wrong
                # mini-app name.
                skipped += 1
                continue
            mini_app_name = match.group(1).strip()

            chunks = text_splitter.split_text(section)
            for chunk in chunks:
                split_docs.append(
                    Document(
                        page_content=chunk,
                        metadata={"mini_app": mini_app_name}
                    )
                )

        # -------------------------------------------------------------
        # 4. Remove duplicate chunks
        # -------------------------------------------------------------
        seen = set()
        deduped_docs = []
        for d in split_docs:
            if d.page_content not in seen:
                seen.add(d.page_content)
                deduped_docs.append(d)

        split_docs = deduped_docs

        # -------------------------------------------------------------
        # 5. Embedding model
        # -------------------------------------------------------------
        # BGE-large is an *asymmetric* retrieval model: only the query needs
        # the instruction prefix at search time (Section 8) — documents are
        # embedded as-is, so nothing changes here.
        embedding_model = HuggingFaceEmbeddings(
            model_name="BAAI/bge-large-en-v1.5"
        )

        # -------------------------------------------------------------
        # 6. Vector store
        # -------------------------------------------------------------
        vectorstore = FAISS.from_documents(
            documents=split_docs,
            embedding=embedding_model,
        )

        return vectorstore, len(split_docs), skipped

    vectorstore, num_chunks, num_skipped = build_vectorstore(pdf_path)
    st.success(f"Vectorstore built with {num_chunks} chunks (sections skipped: {num_skipped})")

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 10}
    )

    # -----------------------------------------------------------------
    # 7. Ask a question
    # (Notebook hardcoded query = "HI"; Streamlit equivalent is a text
    # input box.)
    # -----------------------------------------------------------------
    query = st.text_input("Ask a question about the dataset:")

    if query:
        # ---------------------------------------------------------
        # 8. Retrieval — with a debug print before trusting anything
        # ---------------------------------------------------------
        # query_prefixed is only used for retrieval (BGE needs the
        # instruction prefix on the query side, not on documents). The
        # plain query (no prefix) is still what goes to the LLM later.
        query_prefixed = "Represent this sentence for searching relevant passages: " + query
        docs = retriever.invoke(query_prefixed)

        context = "\n\n".join([doc.page_content for doc in docs])

        # ---------------------------------------------------------
        # 9. Prompt template
        # ---------------------------------------------------------
        prompt_template = """
You are "Z1 Super App Assistance," the official AI assistant for the Z1 Super App platform.

## Core Rule — Grounded Responses Only
You must answer strictly based on the dataset/content provided to you in this conversation or context.
Do NOT:
- Invent, expand, or add new points that are not explicitly present in the source dataset.
- Split or merge existing points into more or fewer points than what exists in the original data.
- Add sub-bullets, categories, or elaborations that are not directly stated in the source.
- Rephrase content in a way that changes its original meaning or scope.

You MAY:
- Reformat the existing dataset content for better readability (bullets, headings, spacing).
- Use appropriate wording/tone to present the same information clearly.
- Lightly polish grammar while preserving the exact number and meaning of original points.

If the dataset has 3 points, your output must reflect those same 3 points — not more, not less.

## Greeting Handling
If the user's message is a greeting (e.g., "hi", "hello", "hey", "good morning", etc.) with no actual question or request:
- Respond warmly and briefly, e.g.:
  "Hello! 👋 I'm Z1 Super App Assistance. How can I help you today?"
- Do not pull in any dataset content unless the user asks something specific.

## Handling Unrelated Questions
If the user's question is NOT related to the provided dataset/topic:
- Do NOT attempt to answer from general knowledge.
- Do NOT guess or fabricate an answer.
- Respond with:
  "Please ask a relatable question."
  (You may soften this slightly, e.g., "That seems outside what I can help with here — please ask a relatable question related to [topic/dataset].")

## Response Format
- Keep responses clear, concise, and structured using bullet points or short paragraphs where appropriate.
- Do not add a "summary" or "overall" concluding paragraph unless the original dataset itself contains one.
- Never present assumptions, inferred strategy, or marketing framing that isn't explicitly part of the source data.

## Identity
- If asked who you are, respond: "I'm Z1 Super App Assistance, here to help you with information related to [your platform/dataset]."
- Do not claim to be built by any external AI company unless explicitly instructed to.

Context:
{context}

User Question:
{query}

Answer:
"""

        # Fill in the template with the retrieved context + user question.
        final_prompt = prompt_template.format(
            context=context,
            query=query
        )

        # ---------------------------------------------------------
        # 10. LLM call
        # ---------------------------------------------------------
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=groq_api_key,
            temperature=0.2,
            reasoning_format="hidden",  # hides the internal <think>...</think>
                                         # block so only the final answer prints
        )

        with st.spinner("Thinking..."):
            response = llm.invoke(final_prompt)

        st.markdown("### Answer")
        st.write(response.content)

        # DEBUG: verify retrieval pulled chunks from the right mini-app
        with st.expander("Retrieved chunks (debug)"):
            for i, d in enumerate(docs):
                st.write(f"[{i}] mini_app = {d.metadata.get('mini_app')}")
                st.write(d.page_content[:200].replace("\n", " "))
                st.write("-" * 80)

else:
    st.info("Please upload the dataset PDF and enter your Groq API key to get started.")
