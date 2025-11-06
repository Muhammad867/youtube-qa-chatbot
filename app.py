import streamlit as st
import re
import sys
from langchain_huggingface import HuggingFaceEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Load environment variables (like your Google API key)
load_dotenv()

# --- Helper Functions (from your original script) ---

def get_video_id(url):
    """Extract video ID from YouTube link."""
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11})", url)
    if match:
        return match.group(1)
    return None

# --- Streamlit Cached Functions ---

@st.cache_data(show_spinner="Fetching available languages...")
def get_available_languages(video_id):
    """Fetches all available transcript languages for a video."""
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        available_codes = [t.language_code for t in transcript_list]
        return available_codes
    except (TranscriptsDisabled, NoTranscriptFound):
        return None
    except Exception as e:
        st.error(f"Error fetching languages: {e}")
        return None

@st.cache_resource(show_spinner="Processing video transcript...")
def load_rag_chain(_video_id, _lang_code):
    """
    Loads all data, processes it, and returns the RAG chain.
    The underscore prefix on args tells st.cache_resource to not hash them.
    """
    try:
        # 1. Fetch Transcript
        api = YouTubeTranscriptApi()
        transcript_list = api.list(_video_id)
        transcript_obj = transcript_list.find_transcript([_lang_code])
        fetched = transcript_obj.fetch()
        transcript = " ".join(snippet.text for snippet in fetched)
        
        # 2. Split
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript])
        
        # 3. Index (Embed and Store)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        
        # 4. Retrieval
        retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
        
        # 5. Augmentation (LLM and Prompt)
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        
        prompt = PromptTemplate(
            template="""
              You are a helpful assistant.
              Answer ONLY from the provided transcript context.
              If the context is insufficient, just say you don't know.

              {context}
              Question: {question}
            """,
            input_variables = ['context', 'question']
        )
        
        def format_docs(retrieved_docs):
            context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
            return context_text
        
        # 6. Chain setup
        parallel_chain = RunnableParallel({
            'context': retriever | RunnableLambda(format_docs),
            'question': RunnablePassthrough()
        })
        
        parser = StrOutputParser()
        main_chain = parallel_chain | prompt | llm | parser
        
        return main_chain
        
    except Exception as e:
        st.error(f"An error occurred during processing: {e}")
        return None

# --- Streamlit App UI ---

st.set_page_config(page_title="YouTube Q&A", layout="wide")
st.title("📺 YouTube Video Q&A Assistant")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar for Setup ---
with st.sidebar:
    st.header("1. Setup")
    url_input = st.text_input("Enter YouTube URL:")
    
    video_id = None
    lang_options = []
    
    if url_input:
        video_id = get_video_id(url_input)
        if not video_id:
            st.error("Invalid YouTube URL. Please try again.")
        else:
            lang_options = get_available_languages(video_id)
            if lang_options is None:
                st.error("Transcripts are disabled or no transcripts found for this video.")

    selected_lang = st.selectbox(
        "Choose Transcript Language:",
        options=["Select"] + lang_options,
        index=0,
        disabled=not lang_options
    )

    # Process button
    if st.button("Process Video", disabled=(selected_lang == "Select")):
        if video_id and selected_lang != "Select":
            # Call the cached function to load and process the chain
            chain = load_rag_chain(video_id, selected_lang)
            if chain:
                st.session_state.rag_chain = chain
                st.session_state.messages = [] # Clear history for new video
                st.success("Video processed! You can now ask questions.")
            else:
                st.error("Failed to process the video.")

# --- Main Chat Interface ---
st.header("2. Chat")

# Display a welcome message if the chain isn't loaded
if "rag_chain" not in st.session_state:
    st.info("Please enter a YouTube URL and select a language in the sidebar, then click 'Process Video' to begin.")

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question about the video...", disabled=("rag_chain" not in st.session_state)):
    
    # 1. Add user message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Get AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Get the loaded chain from session state
            chain = st.session_state.rag_chain
            
            # Invoke the chain
            result = chain.invoke(prompt)
            
            # Display and save the response
            st.markdown(result)
            st.session_state.messages.append({"role": "assistant", "content": result})