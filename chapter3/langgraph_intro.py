import langchain
from langchain_groq import ChatGroq

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model_name="llama-3.3-70b-versatile",temperature=0.7,api_key=groq_key)

# print(llm.invoke("what is the capital of india"))
# This workflow analyzes a job description and, if certain criteria are met, proceeds to generate a job application. It's essentially a simplified pipeline for job application processing.

from typing import TypedDict
from langgraph.graph import START,END,StateGraph
class StateDict(TypedDict):
    job_description: str
    is_suitable : bool
    application: str

def check_job_description(state:StateDict)->StateDict :
    print("******checking if job description is suitable or not****")
    description = state['job_description']
    return ({"is_suitable": len(description) >100})  

def write_application(state:StateDict)->StateDict:
    print("*** write an application for the selected candidate**")
    return {"application":"fake application"}

builder= StateGraph(StateDict) 
builder.add_node("check_description",check_job_description)
builder.add_node("application",write_application)

builder.add_edge(START,"check_description")
builder.add_edge("check_description","application")
builder.add_edge("application",END)

graph = builder.compile()
# from IPython.display import Image, display
# display(Image(graph.get_graph().draw_mermaid_png()))

# Save as HTML file that you can open in browser
res = graph.invoke({"job_description":"fake_jd"})
print(res)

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




