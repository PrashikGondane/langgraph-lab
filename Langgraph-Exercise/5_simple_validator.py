# Simple Validator: Take a username and age in state. Node 1 validates if age >= 18 and sets a boolean flag is_valid. 
# Node 2 generates a welcome message or a rejection message based on that flag.


from langgraph.graph import StateGraph , START, END
from typing import TypedDict , Literal

class ValidateState(TypedDict):
    username : str
    age : int 
    is_valid : bool
    msg : str

def check_age(state : ValidateState):
    if state['age'] >= 18:
        return {'is_valid' : True}
    return {'is_valid' : False}

def wlc_msg(State: ValidateState):
    return {'msg': "welcome, you are eligible for voting"}

def reg_msg(state: ValidateState):
    return {'msg' : 'Sorry, you are not eligible for voting'}

def check_valid(state : ValidateState) -> Literal["wlc_msg","reg_msg"] :
    if state['is_valid']:
        return "wlc_msg"
    return "reg_msg"

graph = StateGraph(ValidateState)

graph.add_node("check_age",check_age)
graph.add_node("wlc_msg",wlc_msg)
graph.add_node("reg_msg",reg_msg)

graph.add_edge(START,"check_age")
graph.add_conditional_edges("check_age",check_valid)
graph.add_edge("wlc_msg",END)
graph.add_edge("reg_msg",END)

workflow = graph.compile()
result = workflow.invoke({
    
    'username': "Prashik",
    'age': 15
})


print(result)
