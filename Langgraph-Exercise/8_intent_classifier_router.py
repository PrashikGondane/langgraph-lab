# Intent Classifier & Router: Build a customer support router. Node 1 classifies an incoming query into "billing", "technical", or "general". 
# Route to three distinct specialist nodes, each with a different system prompt.

from langgraph.graph import StateGraph , START , END
from typing import TypedDict , Annotated , Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage , SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash')
class stuct_output(BaseModel):
    intent : Literal["billing","technical","general"] = Field(description = "return the intent of the user from their query")

structured_model = model.with_structured_output(stuct_output)

class  supportState(TypedDict):
    query : str
    category : Literal["billing","technical","general"]
    ans : str


billing_prompt = ChatPromptTemplate.from_messages([
    ('system',"You are a helpful billing support specialist. Assist with invoices, payments, and refunds."),
    ('human',"{query}")
])
technical_prompt = ChatPromptTemplate.from_messages([
    ('system',"You are a helpful technical support specialist. Assist with technical issue"),
    ('human',"{query}")
])
general_prompt = ChatPromptTemplate.from_messages([
    ('system',"You are a helpful general support specialist. Assist with general query."),
    ('human',"{query}")
])
parser = StrOutputParser()

billing_chain = billing_prompt | model | parser 
technical_chain = technical_prompt | model | parser 
general_chain = general_prompt  | model | parser 

def classifier_node(state: supportState):
    query = state['query']
    result = structured_model.invoke(query)
    return {'category': result.intent}

def billing_node(state: supportState):
    query = state['query']
    result = billing_chain.invoke({'query': query})
    return {'ans' : result}

def technical_node(state: supportState):
    query = state['query']
    result = technical_chain.invoke({'query': query})
    return {'ans' : result}

def general_node(state: supportState):
    query = state['query']
    result = general_chain.invoke({'query': query})
    return {'ans' : result}

def router_fn(state: supportState) -> Literal["billing_node","technical_node","general_node"]:
    if state['category'] == "billing" :
        return "billing_node"
    elif state['category'] == "technical":
            return "technical_node"
    else :
        return "general_node"
graph = StateGraph(supportState)

graph.add_node('billing_node',billing_node)
graph.add_node('technical_node',technical_node)
graph.add_node('general_node',general_node)
graph.add_node('classifier_node',classifier_node)

graph.add_edge(START,'classifier_node')
graph.add_conditional_edges(
    "classifier_node",
    router_fn
)
graph.add_edge("billing_node", END)
graph.add_edge("technical_node", END)
graph.add_edge("general_node", END)

workflow = graph.compile()

result = workflow.invoke({
    'query' : "i want to proceede my refund "
})

print(result)