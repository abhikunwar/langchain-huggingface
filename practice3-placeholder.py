# objective will be
# to use message placeholder
# and complete the prompt
import langchain
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.prompts import SystemMessagePromptTemplate,HumanMessagePromptTemplate,AIMessagePromptTemplate
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model_name="llama-3.3-70b-versatile",temperature=0.7,api_key=groq_key)

history = []
prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("you are an expert, who will answer from context only"),
    MessagesPlaceholder(variable_name="history"),
    HumanMessagePromptTemplate.from_template("here is the question and context, look into the context and answer the question \ Question:{question}")
]
)  

while True:
    user_input = input("please enter your next query: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    prompt_value = prompt.invoke({
            "history": history,
            "question": user_input
            })
    response = llm.invoke(prompt_value)
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content = response.content))

    print(f"Assistant: {response.content}")
  
