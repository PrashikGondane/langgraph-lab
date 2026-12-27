import streamlit as st
from database_backend_tools import chatbot , retrive_all_threads
from langchain_core.messages import HumanMessage, AIMessageChunk
import uuid

#************************ Utility Function ************************************
def generateTreadID():
    thread_id = uuid.uuid4()
    return thread_id

def addThread(thread_id):
    if thread_id  not in st.session_state['chat_threads'] :
        st.session_state['chat_threads'].append(thread_id)     

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])

#this is fuction use coz i use gemini api it retrive the ai message from dict
def extract_text(content):
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""

def onClick():
    thread_id =  generateTreadID() 
    st.session_state['thread_id'] = thread_id
    st.session_state['message_history']=[]
    addThread(st.session_state['thread_id'])


#************************ Session Setup****************************************
# create message_histoy as empty list in session_state dict
if "message_history" not in st.session_state:
    st.session_state['message_history'] = []

if "thread_id" not in st.session_state:
    st.session_state['thread_id'] = generateTreadID()

if "chat_threads" not in st.session_state:
    st.session_state['chat_threads'] = retrive_all_threads()

addThread(st.session_state['thread_id'])
# CONFIG = {'configurable' : {'thread_id': st.session_state['thread_id']}}
CONFIG = {'configurable' : {'thread_id': st.session_state['thread_id']},
"metadata": {
    'thread_id' : st.session_state['thread_id']
},
'run_name' : 'chat_turn'
}


#************************Side bar UI ******************************************
st.sidebar.title('Langraph Chatbot')

if st.sidebar.button('New Chat'):
    onClick()

st.sidebar.header('My Convercation')

for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        temp_messages =[]
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'
            content_text = extract_text(msg.content) 
            temp_messages.append({'role': role, 'content': content_text})

        st.session_state['message_history'] = temp_messages





#************************ Main UI**********************************************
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
    