# Goal: Use MessagesState (from langgraph.graph) and a single chat_node wired to an LLM 
# (such as ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite") or any chat model you have configured) to answer a user message.

from langgraph.graph import StateGraph , START , END, MessagesState
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash')

def chatbot(state : MessagesState):
    response =  model.invoke(state['messages'])
    return {'messages' : [response]}

graph = StateGraph(MessagesState)
graph.add_node('chatbot',chatbot)
graph.add_edge(START , "chatbot")
graph.add_edge("chatbot", END)

workflow = graph.compile()

result = workflow.invoke({
    "messages" : [HumanMessage(content = "hi")]
})

print(result)