from langchain_core.prompts import ChatPromptTemplate,PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline,AutoTokenizer,AutoModelForCausalLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder


prompt = PromptTemplate(
    template = "Tell me a joke about {topic}",
    input_variables=['topic']
)
# prompt = ChatPromptTemplate.from_messages([
#     SystemMessagePromptTemplate.from_template("You are a helpful assistant."),
#     HumanMessagePromptTemplate.from_template("Tell me a joke about {topic}")
# ])
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

# convert langchain prompt into tinyllma prompt format
# print(prompt)
# print(prompt.template)
# prompt = ChatPromptTemplate.from_messages([
#     SystemMessagePromptTemplate.from_template("You are a helpful assistant."),
#     MessagesPlaceholder(variable_name="history"),
#     HumanMessagePromptTemplate.from_template("{question}")
# ])

# Custom function to format messages for TinyLlama chat template
# def format_tinyllama_messages(messages):
#     """Convert LangChain messages to TinyLlama chat format"""
#     hf_messages = []
#     for msg in messages:
#         if msg.type == "system":
#             hf_messages.append({"role": "system", "content": msg.content})
#         elif msg.type == "human":
#             hf_messages.append({"role": "user", "content": msg.content})
#         elif msg.type == "ai":
#             hf_messages.append({"role": "assistant", "content": msg.content})
#     formatted_prompt = tokenizer.apply_chat_template(
#         hf_messages, 
#         tokenize=False, 
#         add_generation_prompt=True
#     )
#     return formatted_prompt
    
print("*****")
# print(prompt_formatting(prompt))
def format_prompt(prompt):
    hf_format = [
        {"role": "system", "content": "You are a funny assistant that tells jokes."},
        {"role": "user", "content": prompt.text}
    ]
    formatted_prompt = tokenizer.apply_chat_template(
        hf_format, 
        tokenize=False, 
        add_generation_prompt=True
    )
    return formatted_prompt
    # return hf_format

chain = (
    prompt 
    |RunnableLambda(format_prompt)
    |llm
    |StrOutputParser()
)

output = chain.invoke({"topic":"AI"})    
print(output)
                     
                     


# # Create Hugging Face pipeline and wrap it in LangChain




# chain = prompt | llm |StrOutputParser()
# chain.invoke({"topic":"AI"})

