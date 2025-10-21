import langchain
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline,ChatHuggingFace
from transformers import pipeline,AutoModelForCausalLM,AutoTokenizer
from enum import Enum
from langchain.output_parsers import EnumOutputParser
from langchain_core.runnables import RunnableLambda
from langchain.output_parsers import PydanticOutputParser
from langchain_core.output_parsers import StrOutputParser

from pydantic import BaseModel, Field
from typing import Literal
from langchain.schema import AIMessage


LOCAL_MODEL_PATH = "F:/my_models/tinyllama-1.1b-chat"

# class IsSuitableJobEnum(Enum):
#     YES = "YES"
#     NO = "NO"

# parser2 = EnumOutputParser(enum=IsSuitableJobEnum) 

parser = StrOutputParser()

class JobSuitability(BaseModel):
    is_suitable: Literal["YES", "NO"] = Field(description="Whether the job is suitable for a junior Java developer")
    reasoning: str = Field(description="Brief reasoning for the decision")
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = Field(description="Confidence level in the assessment")

parser1 = PydanticOutputParser(pydantic_object=JobSuitability)

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_PATH)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

# chat_model = ChatHuggingFace(llm=llm)
    

try:
    structured_llm = llm.with_structured_output(JobSuitability)
except NotImplementedError:
    # Fallback to manual approach
    structured_llm = llm

prompt = PromptTemplate(
    template="""Analyze the given job description for a Junior Java Developer position.

Job Description: {job_description}
and answer the query in job_description,either given job_description is_suitable or not.
Answer in either "YES" or "NO"

Consider these criteria for Junior Java Developer:
- Basic Java knowledge (loops, conditionals, OOP concepts)
- Entry-level requirements  
- Learning opportunities
- Reasonable experience expectations

{format_instructions}

Provide your analysis:""",
    input_variables=["job_description"],
    partial_variables={"format_instructions": parser1.get_format_instructions()}
)

query = "candidate should know basic of java looping and conditional statements"

# formated_query = prompt.invoke({"job_description":query})

# make this formateed query ready for huggingface model
# print(formated_query)
# print(formated_query.text)
def format_prompt(prompt):
    hf_prompt = []
    if hasattr(prompt, "text") and prompt.text:
        user_content = prompt.text
    elif hasattr(prompt, "content") and prompt.content:
        user_content = prompt.content
    else:
        user_content = str(prompt)
    
    hf_prompt.append({"role": "system","content": "You are a friendly chatbot who answer the question asked by user in precise way"})
    hf_prompt.append({"role": "user", "content": user_content}),
    
        
    formatted_prompt = tokenizer.apply_chat_template(
        hf_prompt, 
        tokenize=False, 
        add_generation_prompt=True
    )
    return formatted_prompt  

# final_prompt = format_prompt(formated_query)
# print(final_prompt)

def extract_content(obj):
    """Safely extract content from various object types"""
    if isinstance(obj, str):
        return obj
    elif isinstance(obj, AIMessage):
        return obj.content
    elif hasattr(obj, 'content'):
        return str(obj.content)
    elif hasattr(obj, 'text'):
        return str(obj.text)
    else:
        return str(obj)

def fallback_parser(text_input):
    """Custom parser that handles the parsing logic directly"""
    text = extract_content(text_input)
    print(f"🔄 Parsing text: {text}")
    try:
        # First try direct parsing
        return parser1.parse(text)
    except Exception as json_error:
        if "YES" in text.upper() and "NO" not in text.upper():
            return JobSuitability(
                is_suitable="YES", 
                reasoning="Extracted from response text",
                confidence="MEDIUM"
            )
        elif "NO" in text.upper() and "YES" not in text.upper():
            return JobSuitability(
                is_suitable="NO", 
                reasoning="Extracted from response text", 
                confidence="MEDIUM"
            )
        else:
            return JobSuitability(
                is_suitable="NO", 
                reasoning=f"Could not parse response: {str(json_error)}",
                confidence="LOW"
            )
#  RunnableLambda(fallback_parser)
chain = prompt | RunnableLambda(format_prompt) | structured_llm 
result = chain.invoke({"job_description": query})
print(result)




        

        




