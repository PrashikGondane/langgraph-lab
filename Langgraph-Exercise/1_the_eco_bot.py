# que : The Echo Bot: Build a graph with a single node that takes a text string in state and appends " - processed" to it.

from langgraph.graph import StateGraph, START, END
from typing  import  TypedDict

class TextState(TypedDict):
    text : str

graph = StateGraph(TextState)

def add_text(state: TextState):
    text = state['text']
    return {'text' : text + ' - processed'}   

graph.add_node('add_text',add_text) 

graph.add_edge(START,"add_text")
graph.add_edge('add_text',END)

workflow = graph.compile()

result = workflow.invoke({'text':'hello'})
print(result)