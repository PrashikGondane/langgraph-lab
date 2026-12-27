#wha we learn :
#1. custome project Name for langsmith  => os.environ['LANGCHAIN_PROJECT'] = 'sequential_chain_app'
#2.custome run Name for langsmith => 'run_name':'sequential run 1',
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
#to overight project name for langsmith 
import os 

os.environ['LANGCHAIN_PROJECT'] = 'sequential_chain_app'
load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model = ChatGoogleGenerativeAI(model = 'gemini-3.1-flash-lite')

parser = StrOutputParser()


chain = prompt1 | model | parser | prompt2 | model | parser

config = {
    'run_name':'sequential run 1',
    'tags': ['llm app', 'sequential workflow','final project'],
    'metadata':{'model' : 'gemini-3.1-flash-lite','parser':'String Output Parser'}
}

result = chain.invoke({'topic': 'Unemployment in India'}, config = config)

print(result)
