from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFacePipeline

# Load model + tokenizer
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

# Create Hugging Face pipeline and wrap it in LangChain
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

# ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    HumanMessagePromptTemplate.from_template("{question}")
])

# Custom function to format messages for TinyLlama chat template
def format_tinyllama_messages(messages):
    """Convert LangChain messages to TinyLlama chat format"""
    hf_messages = []
    for msg in messages:
        if msg.type == "system":
            hf_messages.append({"role": "system", "content": msg.content})
        elif msg.type == "human":
            hf_messages.append({"role": "user", "content": msg.content})
        elif msg.type == "ai":
            hf_messages.append({"role": "assistant", "content": msg.content})
    
    # Apply TinyLlama's chat template
    formatted_prompt = tokenizer.apply_chat_template(
        hf_messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    return formatted_prompt

# Create LCEL chain with proper TinyLlama formatting
chain = (
    prompt 
    | RunnableLambda(lambda x: format_tinyllama_messages(x.messages))
    | llm 
    | StrOutputParser()
)

# History list
history = []

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    # Step 1: Prepare input for the chain
    chain_input = {
        "history": history,
        "question": user_input
    }

    # Step 2: Invoke the chain and get raw output
    raw_output = chain.invoke(chain_input)
    
    # Step 3: Extract the assistant's reply (clean after last </s> if needed)
    # For TinyLlama, the response should be clean, but let's keep this for safety
    if "</s>" in raw_output:
        reply = raw_output.split("</s>")[-1].strip()
    else:
        reply = raw_output.strip()

    # Step 4: Update history
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=reply))

    print(f"Assistant: {reply}")