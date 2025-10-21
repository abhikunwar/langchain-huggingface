import langchain
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory,InMemoryChatMessageHistory
from typing import Dict
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_community.chat_message_histories import RedisChatMessageHistory
import os

load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model_name="llama-3.3-70b-versatile",temperature=0.7,api_key=groq_key)

session = {}

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Chain = prompt -> output parser (dummy echo chain)
chain = prompt | llm | StrOutputParser()

# def get_history(session_id: str) -> BaseChatMessageHistory:
#     if session_id not in session:
#         session[session_id] = InMemoryChatMessageHistory()
#     return session[session_id]  

def get_history(session_id: str):
    return RedisChatMessageHistory(
        session_id=session_id,
        url="redis://localhost:6379"
    ) 

chat_with_memory = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_history,
    history_messages_key="history",
    input_messages_key="input"
)
# redis-server.exe redis.windows.conf
session_id = "user_4567"

res1 = chat_with_memory.invoke(
    {"input": "what was my last question"},
    config={"configurable": {"session_id": session_id}}
)
print("Response 1:", res1)