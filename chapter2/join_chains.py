import langchain
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline,AutoTokenizer,AutoModelForCausalLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda,RunnablePassthrough,RunnableParallel,RunnableSequence
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
import os

print(f"HF cache home: {os.getenv('HF_HOME', 'Not set')}")
print(f"Transformers cache: {os.getenv('TRANSFORMERS_CACHE', 'Not set')}")

LOCAL_MODEL_PATH = "F:/my_models/tinyllama-1.1b-chat"




prompt1 = PromptTemplate(
    template = "Write a short story in 50 words only about {topic}" ,
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template = "Analyze the following story's mood:\n{story}",
        input_variables=['story']
)

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_PATH)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

def format_prompt(prompt_input):
    """Handle different input types safely"""
    if hasattr(prompt_input, 'text'):
        content = prompt_input.text
    elif hasattr(prompt_input, 'content'):
        content = prompt_input.content
    else:
        content = str(prompt_input)
    
    hf_format = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content}
    ]
    # hf_format = [
    #     {"role": "system", "content": "You are a funny assistant that tells jokes."},
    #     {"role": "user", "content": prompt.text}
    # ]
    formatted_prompt = tokenizer.apply_chat_template(
        hf_format, 
        tokenize=False, 
        add_generation_prompt=True
    )
    return formatted_prompt

chain1 =( prompt1 | RunnableLambda(format_prompt) | llm | StrOutputParser())


chain2 = prompt2 | RunnableLambda(format_prompt) | llm | StrOutputParser()

# chain = chain1 | chain2
parallel_chain = RunnableParallel(
    {"story_analysis": chain2,
     'short_story':RunnablePassthrough()}
)
final_chain = RunnableSequence(chain1,parallel_chain)

result = final_chain.invoke({"topic": "a rainy day"})
print(result)