import langgraph
from langgraph.graph import START,END,StateGraph


from typing import TypedDict,Literal,Annotated
from operator import add
import asyncio
class StateDict(TypedDict):
    job_description: str
    is_suitable : bool
    application: str
    actions: Annotated[list[str], add]

def check_job_description(state:StateDict)->StateDict :
    print("******checking if job description is suitable or not****")
    description = state['job_description']
    return ({"is_suitable": len(description) <100,"actions":["action1"]})

def write_application(state:StateDict)->StateDict:
    print("*** write an application for the selected candidate**")
    return {"application":"fake application","actions":["action2"]}

builder= StateGraph(StateDict) 
builder.add_node("check_description",check_job_description)
builder.add_node("application",write_application)

def is_suitable_condition(state:StateDict)->Literal["application", END]:
    if state.get("is_suitable"):
        return "application"
    return END

builder.add_edge(START,"check_description")
builder.add_conditional_edges("check_description",is_suitable_condition)
builder.add_edge("application",END)

graph = builder.compile()

res = graph.invoke({"job_description":"fake_jd"})
print(res)
print("^^^^^^^")
async def process_items():
    async for chunk in graph.astream(input={"job_description":"fake_jd"},stream_mode="values"):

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

