# Single-Tool Assistant: Give an LLM a custom @tool for calculate_bmi(weight_kg, height_m). 
# Wire chat_node and ToolNode using tools_condition so the model calls the tool and summarizes the result.+
from langgraph.graph import StateGraph , START , END
from langgraph.graph import add_messages
from typing import TypedDict , Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()

class BMIState(TypedDict):
    messages : Annotated[list , add_messages]

@tool
def calculate_bmi(weight : int , height : float) -> float : 
    """it caluculate the BMI from weight an height , weight is in kg and hight in meter"""
    return weight / (height * height)

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash")
tool = [calculate_bmi]
llm_with_tool = llm.bind_tools(tool)

def chat_node(state: BMIState):
    response = llm_with_tool.invoke(state['messages'])
    return {'messages':[response]}

tool_node = ToolNode(tool)

#conditional node
def should_continue(state : BMIState):
    last_message = state['messages'][-1]
    if last_message.tool_calls :
        return "tool_node"
    return END
    

binder = StateGraph(BMIState)

binder.add_node("chat_node",chat_node)
binder.add_node("tool_node",tool_node)


binder.add_edge(START,"chat_node")
binder.add_conditional_edges('chat_node', should_continue)
binder.add_edge('tool_node','chat_node')

workflow  = binder.compile()

result = workflow.invoke({
    "messages" : [('user','can you calculate by bmi my height is 1.57 and weight is 75 kgs')]
})

print(result)