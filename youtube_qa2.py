#importing libraries
from langchain_huggingface import HuggingFaceEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS, Pinecone
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import sys # Import sys to exit script on error

load_dotenv()

import re

while True:
    link = input("Enter YouTube video link: ")
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11})", link)
    if match:
        video_id = match.group(1)
        break
    else:
        print("❌ Invalid YouTube link. Please try again.")


# --- START OF LANGUAGE SELECTION CHANGES ---
try:
    # Get the list of available transcripts
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)
    # transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
    
    # Get all available language codes
    available_codes = [t.language_code for t in transcript_list]
    
    if not available_codes:
        print("No transcripts found for this video.")
        sys.exit() # Exit if no transcripts

    print(f"Available languages: {', '.join(available_codes)}")

    # Loop to get a valid language choice from the user
    lang_code = ""
    while lang_code not in available_codes:
        lang_code = input("Please choose one of the available language codes (e.g., 'en', 'es'): ")
        if lang_code not in available_codes:
            print("❌ Invalid code. Please try again.")

    print(f"Fetching transcript in '{lang_code}'...")
    # Fetch the chosen transcript
    fetched = transcript_list.find_transcript([lang_code]).fetch()
    
    # Join the text (using snippet['text'] as fetch() returns a list of dicts)
    transcript = " ".join(snippet.text for snippet in fetched)

except TranscriptsDisabled:
    print("❌ Transcripts are disabled for this video.")
    sys.exit() # Exit the script
except NoTranscriptFound:
    print("❌ No transcript could be found for this video.")
    sys.exit() # Exit the script
# --- END OF LANGUAGE SELECTION CHANGES ---


#splitting
print("Splitting transcript into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
# print(f"Number of chunks: {len(chunks)}")

#indexing
print("Creating embeddings and vector store...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

# Retrieval
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# Augmentation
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

# Chain setup
parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

# --- START OF USER QUESTION INPUT CHANGES ---
print("\n✅ Video processed. You can now ask questions.")

# Loop to allow multiple questions
while True:
    question = input("\nAsk a question (or type 'quit' to exit): ")
    
    if question.lower() == 'quit':
        print("Goodbye!")
        break
    
    print("Processing...")
    result = main_chain.invoke(question)
    
    print("\nAnswer:")
    print(result)
# --- END OF USER QUESTION INPUT CHANGES ---