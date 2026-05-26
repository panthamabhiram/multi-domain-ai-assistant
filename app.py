import streamlit as st

from transformers import pipeline

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma

st.set_page_config(
    page_title="Multi-Domain AI Assistant",
    page_icon="🤖"
)

st.title("🤖 Multi-Domain AI Assistant")

st.write("Ask questions from Finance, Education, Healthcare, and Customer Support")

@st.cache_resource
def load_embedding():

    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embedding

embedding = load_embedding()

@st.cache_resource
def load_vectordb():

    vectordb = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding
    )

    return vectordb

vectordb = load_vectordb()

retriever = vectordb.as_retriever(
    search_kwargs={"k": 3}
)

@st.cache_resource
def load_model():

    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-base"
    )

    return generator

generator = load_model()

query = st.text_input("Enter your question")

if query:

    docs = retriever.invoke(query)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {query}
    """

    result = generator(
        prompt,
        max_length=200
    )

    answer = result[0]["generated_text"]

    st.subheader("Answer")

    st.write(answer)

    st.subheader("Retrieved Context")

    for doc in docs:

        st.write(doc.page_content)

        st.caption(
            f"Source: {doc.metadata.get('source')}"
        )