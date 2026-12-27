# Retry Loop (Counter): Create a guess_node that generates a random number between 1 and 5. 
# Add a conditional edge that loops back to guess_node until it rolls a 5, tracking attempts in state.

from langgraph.graph import StateGraph, START , END 
from typing import TypedDict 
import random 
class GessState(TypedDict):
    last_guess : int
    attempt : int

def guess_node(state: GessState):
    return {'last_guess':random.randint(1, 5),
    'attempt' : state['attempt'] +1}

def check_guess(state: GessState):
    if state['last_guess'] ==5:
        return END
    else:
        return "guess_node"

graph = StateGraph(GessState)
graph.add_node("guess_node",guess_node)

graph.add_edge(START,'guess_node')
graph.add_conditional_edges("guess_node",check_guess)

workflow = graph.compile()

result = workflow.invoke({
    'last_guess' : 0,
    'attempt' : 0
})

print(result)