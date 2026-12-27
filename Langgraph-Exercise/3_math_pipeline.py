# Math Pipeline: Define a state with x: int and history: list[str]. Pass x through three nodes 
# (add_ten, multiply_two, subtract_five), logging each step's result into history.
from langgraph.graph import StateGraph , START, END
from typing import TypedDict

class OperationState(TypedDict):
    x: int 
    history : list[str]

def add_ten(state:OperationState):
    new_x = state['x'] +10 
    new_log  = f'added 10 -> {new_x}'
    
    return {
        'x': new_x,
        'history' : state['history'] + [new_log] 
    }

def multiply_two(state:OperationState):
    new_x = state['x'] *2
    new_log = f'multiply by 2 -> {new_x}'
    return {
        'x' : new_x,
        'history' : state["history"]+ [new_log]
    }

def substract_five(state: OperationState):
    new_x = state['x'] -5
    new_log = f'substract by 5 -> {new_x}'
    return {
        'x' : new_x,
        'history' : state["history"]+ [new_log]
    }

graph = StateGraph(OperationState)

graph.add_node('add_ten',add_ten)
graph.add_node('multiply_two',multiply_two)
graph.add_node('substract_five',substract_five)

graph.add_edge(START,'add_ten')
graph.add_edge('add_ten','multiply_two')
graph.add_edge('multiply_two','substract_five')
graph.add_edge('substract_five',END)

workflow = graph.compile()

result = workflow.invoke({
    'x' : 6,
    'history' : []
})

print(result)