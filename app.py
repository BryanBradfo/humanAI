import streamlit as st
import os
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURATION ---
PDF_PATH = "data/GUIDE_SOLIDARITE_2020-web-2.pdf"
FAISS_INDEX_PATH = "faiss_index"
LLM_MODEL = "mistral"
EMBEDDING_MODEL = "nomic-embed-text"


@st.cache_resource(show_spinner="Chargement du RAG et des modèles...")
def load_rag_chain():
    """
    Cette fonction est mise en cache par Streamlit.
    Elle charge les modèles et la base vectorielle une seule fois
    et retourne la chaîne RAG prête à l'emploi.
    """
    # 1. Initialiser les modèles
    llm = OllamaLLM(model=LLM_MODEL)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # 2. Charger la base de données vectorielle depuis le disque
    if not os.path.exists(FAISS_INDEX_PATH):
        st.error(
            f"L'index FAISS n'a pas été trouvé. Veuillez d'abord lancer le script de construction de l'index."
        )
        st.stop()

    # Le 'allow_dangerous_deserialization' est nécessaire pour charger un index FAISS local
    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )

    # 3. Créer le retriever
    retriever = vector_store.as_retriever()

    # 4. Définir le "Prompt Template"
    prompt_template = """
    Tu es un assistant spécialisé dans le "Guide de la Solidarité 2020" de la ville de Paris.
    Réponds à la question de l'utilisateur de manière claire et structurée en te basant EXCLUSIVEMENT sur les informations fournies dans le contexte.
    Ne mentionne pas l'existence du "contexte" dans ta réponse. Agis comme si tu connaissais cette information par cœur.
    Si l'information n'est pas présente, réponds poliment que tu ne disposes pas de cette information dans le guide.

    Contexte: 
    {context}

    Question: 
    {input}

    Réponse utile et structurée:
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)

    # 5. Créer la chaîne de traitement (Chain)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain


def main():
    """
    Fonction principale de l'application Streamlit.
    """
    # Configuration de la page Streamlit
    st.set_page_config(page_title="Chatbot Solidarité Paris", page_icon="🤝")
    st.title("🤝 Chatbot du Guide de la Solidarité 2020")
    st.caption("Posez vos questions sur les aides et services décrits dans le guide.")

    # Chargement de la chaîne RAG (utilise le cache)
    rag_chain = load_rag_chain()

    # Initialisation de l'historique du chat dans l'état de la session
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Affichage des messages de l'historique
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Champ de saisie pour la question de l'utilisateur
    if prompt := st.chat_input("Posez votre question ici..."):
        # Ajout du message de l'utilisateur à l'historique et affichage
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Affichage du message de l'assistant
        with st.chat_message("assistant"):
            # Affichage d'un spinner pendant la génération de la réponse
            with st.spinner("Réflexion en cours..."):
                response = rag_chain.invoke({"input": prompt})
                answer = response["answer"]
                st.markdown(answer)

        # Ajout de la réponse de l'assistant à l'historique
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
