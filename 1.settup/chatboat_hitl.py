# Build a Python CLI stock-assistant chatbot using LangGraph and ChatOpenAI with two tools: get_stock_price(symbol) 
# to fetch live quotes from the Alpha Vantage GLOBAL_QUOTE API, and purchase_stock(symbol, quantity) to simulate buying 
# shares by pausing execution with LangGraph's interrupt() for human approval (yes/no) before returning a "success" or "cancelled" 
# status. Define a ChatState with a messages list using the add_messages reducer, wire a chat_node (bound to both tools) to a 
# ToolNode via tools_condition with a loop back to chat_node, and compile the graph with an in-memory MemorySaver checkpointer. 
# Finally, implement an interactive CLI loop using a fixed thread_id that exits on exit/quit, checks result.get("__interrupt__", []) after each turn to prompt the user and resume execution with Command(resume=decision), and prints the assistant's final message.
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, HumanMessageChunk
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph , START , END
from langgraph.types import interrupt, Command
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_core.tools import tool 
from langgraph.prebuilt import ToolNode, tools_condition 
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
import requests
import os 

load_dotenv()

# ====== tools=========

@tool
def get_stock_price(symbol:str):
    """
    It return the stock price of the compancy 
    """
    api_key = os.getenv("Alpha_Vantage")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}" 
    r = requests(url)
    return r.json()

@tool
def purchase_stock(symbol : int, quantity: int):
    """it get the symbol: the company name , and the quantity : the quantity of share 
    and it ask user for the permition to buy stock it if user give then it brouth the stock """
    decision = interrupt(f"do you agree to buy the {quantity} stock of {symbol} : yes/no ")
    if isinstance(decision , str) and decision.lower().strip() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }
    else:
        return {
            "status": "canclled",
            "message":  f"Purchase of {quantity} shares of {symbol} was declined by human.", 
            "symbol": symbol,
            "quantity": quantity,
        }


# ========llm bind=================
tools = [get_stock_price, purchase_stock]
llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash")
llm_with_tools = llm.bind_tools(tools)

# =========State===================
class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

# ======== Node function============
def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messaages": [response]}

tool_node = ToolNode(tools)

# =========Build graph=============
memory = InMemorySaver()    

graph = StateGraph(ChatState)
graph.add_node("chat_node",chat_node)
graph.add_node("tools",tool_node)

graph.add_edge(START,"chat_node")
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge("tools","chat_node")

chatbot = graph.compile(checkpointer= memory)

# ============= chatbot=================
if "__Name__" == "__main__":
    
    thread_id  = "demo-thread"
    while True :
        user_input : input("You: ")
        if user_input.lower().strip()  in {"exit","quit","bye"}:
            print("Goodbye...")
            break

        result = chatbot.invoke(
            {
                "messages" : [HumanMessage(content = user_input)]
            },
            config = {"configurable": {"thread_id" : thread_id}}
        )

        interrupts = result.get("__interrupt__",[])
        
        if interrupts:
            # Our interrupt payload is the string we passed to interrupt(...)
            prompt_to_human = interrupts[0].value
            print(f"HITL: {prompt_to_human}")
            decision = input("Your decision: ").strip().lower()

            # Resume graph with the human decision ("yes" / "no" / whatever)
            result = chatbot.invoke(
                Command(resume=decision),
                config={"configurable": {"thread_id": thread_id}},
            )

        # Get the latest message from the assistant
        messages = result["messages"]
        last_msg = messages[-1]
        print(f"Bot: {last_msg.content}\n")
