from langchain_core.messages import SystemMessage, HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import AIMessage,HumanMessage
from langchain_core.prompts import SystemMessagePromptTemplate,HumanMessagePromptTemplate


# Create a pipeline with a small model:
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.03,
    ),
)
llm = ChatHuggingFace(llm=llm)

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
