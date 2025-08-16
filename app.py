# app.py

import streamlit as st
import os
import re
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

FAISS_INDEX_PATH = "faiss_index"
LLM_MODEL = "mistral"
EMBEDDING_MODEL = "nomic-embed-text"


@st.cache_resource(
    show_spinner="Chargement de HumanAI et de sa base de connaissance..."
)
def load_dependencies():
    """Charge les dépendances lourdes une seule fois."""
    llm = OllamaLLM(model=LLM_MODEL)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if not os.path.exists(FAISS_INDEX_PATH):
        st.error(
            "L'index FAISS n'a pas été trouvé. Veuillez le construire en lançant : streamlit run build_index.py"
        )
        st.stop()

    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    retriever = vector_store.as_retriever(
        search_type="mmr", search_kwargs={"k": 10}
    )  # On prend plus de documents pour avoir une chance de trouver le lieu

    return llm, retriever


def create_rag_chain(llm, context):
    """Crée la chaîne RAG avec un contexte déjà filtré."""
    prompt_template = """
    Tu es HumanAI, un assistant bienveillant. Ta mission est de synthétiser les informations du CONTEXTE pour répondre à la QUESTION.
    - Rédige une réponse utile et claire en te basant EXCLUSIVEMENT sur les faits présents dans le CONTEXTE.
    - Ne mentionne jamais le mot "contexte".
    - Ne cite que les informations (adresses, horaires) qui sont explicitement dans le CONTEXTE. N'invente rien.

    CONTEXTE:
    {context}

    QUESTION:
    {input}

    RÉPONSE:
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)

    # On crée une chaîne simple qui ne fait que synthétiser
    document_chain = create_stuff_documents_chain(llm, prompt)

    # On crée un retriever "bidon" qui renverra toujours notre contexte déjà filtré
    # C'est une astuce pour réutiliser create_retrieval_chain
    class PassthroughRetriever:
        def invoke(self, input):
            return context

    return create_retrieval_chain(PassthroughRetriever(), document_chain)


def extract_location(query):
    """Extrait une ville ou un arrondissement de la question. Simpliste mais efficace."""
    # Cherche des motifs comme "à Pantin", "Paris 18e", "sur Lyon"
    match = re.search(
        r"\b(à|sur|de|dans)\s+([A-Za-zÀ-ÿ\-]+(\s\d{1,2}e)?)", query, re.IGNORECASE
    )
    if match:
        return match.group(2).strip()
    return None


def main():
    st.set_page_config(page_title="HumanAI", page_icon="🤝")
    st.title("🤝 HumanAI")
    st.caption("Votre assistant d'information pour la solidarité en France.")

    llm, retriever = load_dependencies()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("Sources utilisées"):
                    for source in message["sources"]:
                        st.info(
                            f"**Fichier :** {source['name']}\n\n**Extrait :**\n\n{source['extract']}"
                        )

    if prompt := st.chat_input("Posez votre question ici..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Recherche d'informations..."):
                # --- NOUVELLE ARCHITECTURE "ZERO TRUST" ---

                # 1. On récupère un large éventail de documents potentiels
                retrieved_docs = retriever.invoke(prompt)

                # 2. On identifie le lieu dans la question
                location = extract_location(prompt)

                # 3. On filtre les documents en Python (pas de confiance au LLM)
                filtered_docs = []
                if location:
                    for doc in retrieved_docs:
                        if location.lower() in doc.page_content.lower():
                            filtered_docs.append(doc)
                else:
                    # Si aucun lieu n'est demandé, on garde tous les documents
                    filtered_docs = retrieved_docs

                # 4. On génère la réponse
                final_answer = ""
                sources = []

                if not filtered_docs:
                    # SI AUCUN DOCUMENT NE CONTIENT LE LIEU, ON NE PASSE PAS PAR LE LLM
                    if location:
                        final_answer = f"Je suis désolé, mais je n'ai trouvé aucune information spécifique pour **{location}** dans mes documents. Pour une aide locale, je vous recommande de contacter le Centre Communal d'Action Sociale (CCAS) de **{location}**."
                    else:
                        final_answer = "Je n'ai pas pu trouver d'information pertinente. Pouvez-vous préciser votre question, par exemple en indiquant une ville ?"
                else:
                    # S'il y a des documents filtrés, on les envoie au LLM pour la synthèse
                    rag_chain = create_rag_chain(llm, filtered_docs)
                    response = rag_chain.invoke(
                        {"input": prompt, "context": filtered_docs}
                    )
                    final_answer = response["answer"]

                    # On prépare les sources pour l'affichage
                    for doc in filtered_docs:
                        source_name = os.path.basename(
                            doc.metadata.get("source", "Inconnue")
                        )
                        sources.append(
                            {"name": source_name, "extract": doc.page_content}
                        )

                st.markdown(final_answer)
                if sources:
                    with st.expander("Sources utilisées pour cette réponse"):
                        for source in sources:
                            st.info(
                                f"**Fichier :** {source['name']}\n\n**Extrait :**\n\n{source['extract']}"
                            )

        st.session_state.messages.append(
            {"role": "assistant", "content": final_answer, "sources": sources}
        )


if __name__ == "__main__":
    main()
