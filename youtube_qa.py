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



# video_id = "Gfr50f6ZBvo"

try:
    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id, languages=["en"])
    # fetched is iterable; each element has .text, .start, .duration
    transcript = " ".join(snippet.text for snippet in fetched)
    # print(transcript)

except TranscriptsDisabled:
    print("Transcripts are disabled for this video.")
except NoTranscriptFound:
    print("No transcript found in the given language(s).")

# print(fetched)

#splitting
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
# print(f"Number of chunks: {len(chunks)}")

#indexing
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

# print(vectorstore.index_to_docstore_id)

# Retrieval
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
# print(retriever.invoke("What is the main topic of the video?"))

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

# question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
# retrieved_docs = retriever.invoke(question)
# print(retrieved_docs)

def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text

# context_text = format_docs(retrieved_docs)

# final_prompt = prompt.invoke({"context": context_text, "question": question})

# answer = llm.invoke(final_prompt)
# print(answer.content)

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

result = main_chain.invoke('Can you summarize this video?')
print(result)
