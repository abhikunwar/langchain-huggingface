from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# 🔹 Load your Hugging Face model and tokenizer
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

# 🔹 Set up a text-generation pipeline
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

# 🔹 Create your prompt template with history
prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    HumanMessagePromptTemplate.from_template("{question}")
])

# 🔹 Keep track of chat history
history = []

# 🔹 Chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    # Step 1: Create full list of messages using prompt + history
    prompt_value = prompt.invoke({"history": history, "question": user_input})

    # Step 2: Convert LangChain messages to Hugging Face format
    hf_messages = []
    for msg in prompt_value.messages:
        if msg.type == "system":
            hf_messages.append({"role": "system", "content": msg.content})
        elif msg.type == "human":
            hf_messages.append({"role": "user", "content": msg.content})
        elif msg.type == "ai":
            hf_messages.append({"role": "assistant", "content": msg.content})

    # Step 3: Use tokenizer to format into a chat prompt
    prompt_str = tokenizer.apply_chat_template(hf_messages, tokenize=False, add_generation_prompt=True)

    # Step 4: Pass to model and get response
    response = llm.invoke(prompt_str)
    reply = response.strip().split("</s>")[-1].strip()

    # Step 5: Add to history
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=reply))

    print(f"Assistant: {reply}")
