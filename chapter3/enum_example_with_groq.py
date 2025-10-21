import langchain
from langchain_groq import ChatGroq

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
load_dotenv()
from pydantic import BaseModel,Field
from typing import Literal
groq_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model_name="llama-3.3-70b-versatile",temperature=0.7,api_key=groq_key)

class JobSuitability(BaseModel):
    is_suitable: Literal["YES", "NO"] = Field(description="Whether the job is suitable for a junior Java developer")
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = Field(description="Confidence level in the assessment")


prompt_template = (
    "Given a job description, decide whether it suites a junior Java developer."
    "\nJOB DESCRIPTION:\n{job_description}\n"
)
prompt = PromptTemplate(
    template = prompt_template,
    input_variables=['job_description']
)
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



# chain = prompt | llm
# output = chain.invoke({"job_description": job_description})
# print(output.content)

llm_with_st_output = llm.with_structured_output(JobSuitability)
# new_chain = prompt | llm_with_st_output
# new_output = new_chain.invoke({"job_description": job_description})
# print("****")
# print(new_output)

# now will try to put this chain in one of the node

from typing import TypedDict
from langgraph.graph import StateGraph,START,END
class StateDict(TypedDict):
    job_description:str
    is_suitable:bool
    application:str
    confidence:str

def validateDescription(state):
    print("looking into job_description")
    job_desciption = state['job_description']    
    chain = prompt | llm_with_st_output
    new_output = chain.invoke({"job_description": job_desciption})
    is_suitable_bool = new_output.is_suitable == "YES"  # This compares the response value to "YES"
    confidence_level = new_output.confidence
    return {"is_suitable":is_suitable_bool,"confidence": confidence_level}

def is_suitable_condition(state:StateDict)->Literal['application',END]:
    if state.get("is_suitable"):
        return 'application'
    else:
        return END
    
def write_application(state):
    print("*** write an application for the selected candidate**")
    return {"application":"fake application"}  
  
builder= StateGraph(StateDict) 
builder.add_node("check_description",validateDescription)
builder.add_node("application",write_application)  

builder.add_edge(START,"check_description")
builder.add_conditional_edges("check_description",is_suitable_condition)
builder.add_edge("application",END)

graph = builder.compile()

# res = graph.invoke({"job_description":job_description})
# print(res)
# print("^^^^^^^")





import asyncio
async def process_items():
    async for chunk in graph.astream(input={"job_description":job_description},stream_mode="values"):

        print(chunk)
        print("\n\n")
asyncio.run(process_items())

print("done")

mermaid_code = graph.get_graph().draw_mermaid()

html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
        mermaid.initialize({{ startOnLoad: true }});
    </script>
</head>
<body>
    <pre class="mermaid">
        {mermaid_code}
    </pre>
</body>
</html>
"""

with open("workflow_graph.html", "w") as f:
    f.write(html_content)

print("✅ Graph saved as workflow_graph.html - open this file in your browser!")






