# Goal: Define a state with number: int and result: int. 
# Do not create a separate classifier node before branching—attach a conditional edge directly from START that inspects state['number'] 
# and routes even numbers to double_node (returns number * 2) and odd numbers to triple_node (returns number * 3).

from langgraph.graph import StateGraph, START, END
from typing import TypedDict , Literal

class OperationState(TypedDict):
    number : int
    result : int

def double_node(state : OperationState):
    return {'result' : state['number'] * 2}

def triple_node(state : OperationState):
    return { 'result' : state['number'] * 3}

def router_fn(state : OperationState) -> Literal['double_node', 'triple_node']:
    if state['number'] % 2 == 0 : 
        return "double_node"
    return "triple_node"

graph = StateGraph(OperationState)

graph.add_node('double_node' , double_node)
graph.add_node('triple_node', triple_node)

graph.add_conditional_edges(START , router_fn)
graph.add_edge("double_node", END)
graph.add_edge("triple_node",END)

workflow = graph.compile()

result = workflow.invoke({
    'number' : 6
})

print(result)