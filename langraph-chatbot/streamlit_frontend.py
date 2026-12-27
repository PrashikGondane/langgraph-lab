import streamlit as st
from langraph_backend import chatbot
from langchain_core.messages import HumanMessage


#CONFIG
CONFIG = {'configurable' : {'thread_id': '1'}}
# create message_histoy as empty list in session_state dict
if "message_history" not in st.session_state:
    st.session_state['message_history'] = []

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('type hear..')

if user_input :
    #First add the message to message_history 
    st.session_state['message_history'].append({'role':'user','content':user_input})
    with st.chat_message('user'):
        st.text(user_input)
    
    #First add the message to message_history 
    responce = chatbot.invoke({'messages':[HumanMessage(content = user_input)]},config = CONFIG)
    st.session_state['message_history'].append({'role':'assistant','content':responce['messages'][-1].content[0]['text']})
    with st.chat_message('assistant'):
        st.text(responce['messages'][-1].content[0]['text'])