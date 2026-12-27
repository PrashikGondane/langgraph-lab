# State Reducer Practice: Use Annotated[list[str], operator.add] on a logs field.
# Build a 3-node graph where each node returns only its own log string without manually copying previous list items.
from langgraph.graph import StateGraph , START , END
from typing import TypedDict , Annotated
from operator import add
class OperationState(TypedDict):
    x: int 
    history : Annotated[list[str], add]

def add_ten(state:OperationState):
    new_x = state['x'] +10 
    
    return {
        'x': new_x,
        'history' : [f'added 10 -> {new_x}'] 
    }

def multiply_two(state:OperationState):
    new_x = state['x'] *2

    return {
        'x' : new_x,
        'history' : [f'multiply by 2 -> {new_x}']
    }

def substract_five(state: OperationState):
    new_x = state['x'] -5
    return {
        'x' : new_x,
        'history' : [f'substract by 5 -> {new_x}']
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
