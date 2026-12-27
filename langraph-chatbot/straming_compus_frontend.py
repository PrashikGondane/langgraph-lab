import streamlit as st
from langraph_backend import chatbot
from langchain_core.messages import HumanMessage, AIMessageChunk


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
    
   # problem with this is it can't we use with gmini api 
    with st.chat_message('assistant'):

        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config= {'configurable': {'thread_id': 'thread-1'}},
                stream_mode= 'messages'
            )
        )


    st.session_state['message_history'].append({'role':'assistant','content':ai_message})
    