import langchain
# create enum parser then check either you are getting Yes or No
from enum import Enum
import transformers
from transformers import pipeline,AutoModelForCausalLM,AutoTokenizer
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import EnumOutputParser
from langchain_core.runnables import RunnableLambda
LOCAL_MODEL_PATH = "F:/my_models/tinyllama-1.1b-chat"

class EnumTest(Enum):
    YES = "YES"
    NO = "NO"


model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_PATH)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

chat_model = ChatHuggingFace(llm=llm)

prompt_template = (
    "Given a job description, decide whether it suites a junior Java developer."
    "\nJOB DESCRIPTION:\n{job_description}\n"
)
prompt = PromptTemplate(
    template = prompt_template,
    input_variables=['job_description']
)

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


job_description = """
PLC-Software Engineer (m/f/d) in Mechanical Engineering
Glaston Germany GmbH
Neuhausen-Hamberg
Permanent Employment
Home Office Possible, Full-time
Posted: 1 day ago
Glaston Germany GmbH logo
PLC-Software Engineer (m/f/d) in Mechanical Engineering
Glaston Germany GmbH

Glaston is an international brand with world-leading companies that represent cutting-edge machines, systems, and services in the processing of architectural, automotive, and display glass.

With over 50 years of experience at our location in Neuhausen near Pforzheim, we sustainably improve and secure our customers' productivity in the manufacturing of architectural glass. We owe this success to our motivated and dedicated employees and have thus become one of the leading providers of automated and custom-made systems.

Does working with software come naturally to you and do you want to launch your career with a Hidden Champion?
Are your passion for software solutions and love for different technologies ideal prerequisites for restoring machines to their former strength?
Do you have a strong service mindset and enjoy working with customers?

Then come to Glaston! We are looking for reinforcement for our Service Upgrades department starting immediately!

PLC-SOFTWARE ENGINEER (M/F/D) IN MECHANICAL ENGINEERING

As a PLC-Software Engineer (m/f/d) in mechanical engineering, your areas of responsibility include:

Development and advancement of customer orders and upgrade concepts

Independent and timely processing of customer projects and provision of necessary documents

Support for commissioning and service personnel in-house and on-site with customers

These requirements you must bring:

Qualified technical education: Technician, degree, or comparable qualification

Several years of professional experience in a service environment, ideally in mechanical and plant engineering

Extensive knowledge in various PLC programming languages (e.g., S7Classic, TIA, Simotion)

You will benefit from the following with us:

Excellent framework conditions (e.g., attractive salary model, flexible working hours with flextime and home office options)

Attractive work environment in an idyllic rural location

Comprehensive mobility support (e.g., charging stations for electric cars)

Workplace wellbeing

Key Points in English:

Position: PLC Software Engineer in Mechanical Engineering

Company: Glaston Germany GmbH (glass processing machinery)

Location: Neuhausen-Hamberg (near Pforzheim, Germany)

Requirements: Technical education, PLC programming experience (Siemens S7, TIA, Simotion), service experience

Benefits: Flexible hours, home office, attractive salary, rural location, EV charging """



# formatted_prompt = prompt.invoke({"job_description": job_description})

# llm_specific_prompt = format_prompt(formatted_prompt)


# print(llm_specific_prompt)

output_parser = EnumOutputParser(enum=EnumTest)

# output1 = llm(llm_specific_prompt)
# print(output1)
print("*************")

chain = (
    prompt 
    |RunnableLambda(format_prompt)
    |llm
    |output_parser
    
)

output = chain.invoke({"job_description": job_description})    
print(output)




