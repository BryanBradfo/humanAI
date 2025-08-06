# chatbot_rag.py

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
# Assurez-vous que le fichier PDF est dans le même dossier que le script
PDF_PATH = "data/GUIDE_SOLIDARITE_2020-web-2.pdf"
FAISS_INDEX_PATH = "faiss_index"
# Nom des modèles Ollama que nous avons téléchargés
LLM_MODEL = "mistral"
EMBEDDING_MODEL = "nomic-embed-text"


def create_rag_chain():
    """
    Cette fonction met en place toute la chaîne RAG et la retourne.
    """
    # 1. Initialiser les modèles depuis Ollama
    # Le LLM qui va générer les réponses
    llm = OllamaLLM(model=LLM_MODEL)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if os.path.exists(FAISS_INDEX_PATH):
        print("Chargement de la base de données vectorielle existante...")
        vector_store = FAISS.load_local(
            FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
        print("Base de données chargée avec succès.")
    else:
        # Si elle n'existe pas, on suit le processus de création initial
        print("Création d'une nouvelle base de données vectorielle...")

        # Charger le document PDF
        print(f"Chargement du document PDF depuis : {PDF_PATH}")
        if not os.path.exists(PDF_PATH):
            raise FileNotFoundError(
                f"Le fichier PDF n'a pas été trouvé à l'emplacement : {PDF_PATH}"
            )

        loader = PyPDFLoader(file_path=PDF_PATH)
        documents = loader.load()
        print(f"Le document a été chargé. Nombre de pages : {len(documents)}")

        # Découper le document
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=100
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Le document a été découpé en {len(chunks)} morceaux (chunks).")

        # Créer la base de données et la sauvegarder
        vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
        vector_store.save_local(FAISS_INDEX_PATH)
        print(
            f"Base de données créée et sauvegardée dans le dossier '{FAISS_INDEX_PATH}'."
        )

    # Le reste de la fonction est inchangé
    retriever = vector_store.as_retriever()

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

    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain


def main():
    """
    Fonction principale pour lancer le chatbot interactif.
    """
    print("Initialisation du chatbot RAG...")
    try:
        rag_chain = create_rag_chain()
        print("\n--- Chatbot Handicap Paris 2020 ---")
        print("Bonjour ! Posez-moi une question sur le Guide de la Solidarité 2020.")
        print("Tapez 'quitter' pour arrêter le programme.")

        while True:
            # 8. Boucle interactive pour poser des questions
            user_input = input("\nVotre question: ")
            if user_input.lower() == "quitter":
                print("Au revoir !")
                break

            # Invocation de la chaîne RAG avec la question de l'utilisateur
            response = rag_chain.invoke({"input": user_input})

            # Affichage de la réponse
            print("\nRéponse:")
            print(response["answer"])

    except Exception as e:
        print(f"\nUne erreur est survenue: {e}")


if __name__ == "__main__":
    main()
