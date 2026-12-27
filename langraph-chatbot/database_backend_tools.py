from langgraph.graph import StateGraph , START, END
from typing import TypedDict , Annotated
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages 
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode , tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
import sqlite3
import requests
import os

load_dotenv()

# -------------------
# 1. LLM
# -------------------
llm = ChatGoogleGenerativeAI(model ="gemini-3.1-flash-lite" )


# -------------------
# 2. Tools
# -------------------
wrapper = DuckDuckGoSearchAPIWrapper(region="us-en", max_results=5)
search_tool = DuckDuckGoSearchRun(api_wrapper=wrapper)

@tool
def caluculator(first_num : float, second_num : float, operation : str, ) -> dict:
    """
        Perform arithmatic operation in two numb
        Support operation : add, sub, mul, div
    """
    if operation == 'add' :
        result =  first_num + second_num
    elif operation == 'sub' :
        result =  first_num - second_num
    elif operation == 'mul' :
        result =  first_num * second_num
    elif operation == 'div' :
        result =  first_num / second_num
    else:
        return {"error": f"Unsupported operation '{operation}'"}
         
    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
   

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    api_key = os.getenv("Alpha_Vantage")
    if not api_key:
        return {"error": "Missing ALPHA_VANTAGE_API_KEY in environment variables."}

    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        return {"error": str(e)}



# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 4. Nodes
# -------------------
def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {'messages':[response]}

tools = [search_tool,caluculator,get_stock_price]
tool_nodes = ToolNode(tools)

llm_with_tools = llm.bind_tools(tools)
# -------------------
# 5. Checkpointer
# -------------------
conn = sqlite3.connect(database = 'chatbot.db',check_same_thread= False)
checkpointer = SqliteSaver(conn =conn)

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)

graph.add_node('chat_node',chat_node)
graph.add_node('tools',tool_nodes)

graph.add_edge(START,'chat_node')
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer = checkpointer)

#database funciton
def retrive_all_threads():
    all_threads = set() 
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)