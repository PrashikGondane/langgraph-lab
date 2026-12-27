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
    
   
   
    # Stream only AI message chunks
    def response_generator():
        for message_chunk, metadata in chatbot.stream(
            {'messages': [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode='messages'
        ):
            if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                content = message_chunk.content
                # Case 1: Content is a list of blocks (e.g., Gemini)
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text", "")
                            if text:
                                yield text
                
                # Case 2: Content is a plain string (e.g., OpenAI / older models)
                elif isinstance(content, str) and content:
                    yield content

    with st.chat_message('assistant'):
        ai_message = st.write_stream(response_generator()) 

    st.session_state['message_history'].append({'role':'assistant','content':ai_message})
    