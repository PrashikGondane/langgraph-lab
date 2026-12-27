# que : Two-Step Formatter: Create a 2-node linear pipeline (clean_node -> shout_node) 
# that strips whitespace from an input string in node 1 and converts it to uppercase in node 2.

from langgraph.graph import StateGraph, START , END
from typing import TypedDict

class UpperState(TypedDict):
    text : str 

def clean_node(state:UpperState):
    text = state['text']
    return {'text': text.strip()}

def shout_node(state:UpperState):
    text = state['text']
    return {'text': text.upper()}

graph = StateGraph(UpperState)

graph.add_node('clean_node',clean_node)
graph.add_node('shout_node',shout_node)

graph.add_edge(START,'clean_node')
graph.add_edge('clean_node','shout_node')
graph.add_edge('shout_node',END)

workflow  = graph.compile()

result = workflow.invoke({'text':'my name is prashik gondane'})
print(result)