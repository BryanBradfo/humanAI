import os
import shutil
import streamlit as st
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama.embeddings import OllamaEmbeddings

# --- CONFIGURATION ---
DATA_FOLDER = "data"
FAISS_INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "nomic-embed-text"


def clean_text(text: str) -> str:
    """
    Nettoie le texte extrait des PDF en supprimant les artefacts courants.
    """
    # Remplace les artefacts uniXXXX par un espace
    text = re.sub(r"uni[0-9a-fA-F]{4}", " ", text)

    # Remplace les espaces insécables et autres espaces spéciaux par un espace normal
    text = text.replace("\u00a0", " ")

    # Remplace les retours à la ligne et tabulations multiples par un seul espace
    text = re.sub(r"\s+", " ", text)

    # Gère les césures de mots en fin de ligne (ex: "explo- ration")
    text = text.replace("-\n", "")

    return text.strip()


def build_index():
    st.set_page_config(page_title="Construction de l'Index", page_icon="🛠️")
    st.title("🛠️ Construction de la base de connaissance de HumanAI")

    all_pages = []
    pdf_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".pdf")]

    if not pdf_files:
        st.error(f"Aucun fichier PDF trouvé dans le dossier '{DATA_FOLDER}'.")
        st.stop()

    st.info(f"Début du chargement de {len(pdf_files)} document(s) PDF...")

    progress_bar = st.progress(0, text="Chargement des documents...")
    for i, pdf_file in enumerate(pdf_files):
        file_path = os.path.join(DATA_FOLDER, pdf_file)
        st.write(f"Chargement de : `{pdf_file}`")
        loader = PyPDFLoader(file_path=file_path)
        pages = loader.load()

        # On boucle sur chaque page chargée et on nettoie son contenu
        for page in pages:
            page.page_content = clean_text(page.page_content)

        all_pages.extend(pages)
        progress_bar.progress((i + 1) / len(pdf_files), text=f"Chargé : {pdf_file}")

    st.success(
        f"Tous les documents ont été chargés et nettoyés. Pages : {len(all_pages)}"
    )

    st.info("Découpage des documents en morceaux (chunks)...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(all_pages)
    st.success(f"Découpé en {len(chunks)} morceaux (chunks).")

    st.info("Création des embeddings et construction de l'index FAISS...")
    st.warning("Cette étape peut prendre du temps. Veuillez patienter.")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    with st.spinner("Vectorisation des chunks et création de l'index..."):
        vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

    st.info(f"Sauvegarde de l'index dans le dossier '{FAISS_INDEX_PATH}'...")
    if os.path.exists(FAISS_INDEX_PATH):
        shutil.rmtree(FAISS_INDEX_PATH)
    vector_store.save_local(FAISS_INDEX_PATH)

    st.balloons()
    st.success(
        "🎉 L'index a été reconstruit avec du texte propre ! Vous pouvez lancer `app.py`."
    )


if __name__ == "__main__":
    build_index()
