import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

load_dotenv(override=True)

# Configuration de la page
st.set_page_config(page_title="RAG OCP", layout="wide")
st.title("💬 Chatbot RAG - Rapport OCP 2023")

# Chargement et indexation du PDF (une seule fois)
@st.cache_resource
def load_rag():
    loader = PyPDFLoader("Rapport_Financier_Annuel_OCP_2023.pdf")
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=16
    )
    chunks = splitter.split_documents(pages)
    
    embedding_model = OpenAIEmbeddings()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="ocp_collection"
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    return retriever

retriever = load_rag()

# Prompt template
prompt_template = """
Answer the following question based only on the provided context:
<context>
    {context}
</context>
<question>
    {question}
</question>
"""

# LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Historique des messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Afficher l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input utilisateur
if user_input := st.chat_input("Posez votre question sur le rapport OCP..."):
    
    # Afficher la question
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    
    # RAG : Retrieval + Generation
    docs = retriever.invoke(user_input)
    context = "\n".join([doc.page_content for doc in docs])
    prompt = prompt_template.format(context=context, question=user_input)
    response = llm.invoke(prompt)
    
    # Afficher la réponse
    with st.chat_message("assistant"):
        st.markdown(response.content)
    st.session_state.messages.append({"role": "assistant", "content": response.content})

