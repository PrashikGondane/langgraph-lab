# Quality Gate (Self-Correction): Node 1 drafts a 1-sentence tweet about Python. Node 2 checks if the character count is under 100. 
# If it exceeds 100 characters, route back to Node 1 with feedback to shorten it (cap at 3 retries).
from langchain_core.prompts import PromptTemplate
from langgraph.graph import StateGraph , START, END
from typing import TypedDict 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages  import HumanMessage , AIMessage , SystemMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model = "gemini-3.5-flash")

class TweetState(TypedDict):
    topic : str
    tweet : str
    char_count : int
    feedback : str
    retries_cap : int

def draft_tweet_node(state : TweetState):
    topic = state['topic']
    feedback = state.get('feedback', "")
    retries = state.get('retries_cap', 0)
    prompt = f"""You are a professional digital content writer.
    Draft a single 1-sentence tweet about {topic}. Keep it under 100 characters."""

    if feedback:
        prompt += f"\n\nYour previous draft was: '{state['tweet']}'\nFeedback: {feedback}"
    
    response  = model.invoke(prompt)
    return {"tweet": response.content.strip(),
         "retries_cap": retries + 1,}


def count_tweet_char(state : TweetState):
    tweet = state['tweet']
    count =  len(tweet)

    if count > 100:
        feedback = (
            f"Too long ({count} characters). "
            "Shorten it to strictly under 100 characters while keeping the meaning."
        )
    else:
        feedback = ""

    return {
        "char_count": count,
        "feedback": feedback,
    }

def check_tweet(state : TweetState):
    if state['char_count'] <= 100:
        return END
    elif state['retries_cap'] >=3:
        return END
    else:
        return "draft_tweet_node"

graph = StateGraph(TweetState)

graph.add_node('draft_tweet_node',draft_tweet_node)
graph.add_node('count_tweet_char', count_tweet_char)

graph.add_edge(START , 'draft_tweet_node')
graph.add_edge('draft_tweet_node','count_tweet_char')
graph.add_conditional_edges('count_tweet_char', check_tweet)


workflow = graph.compile()

result = workflow.invoke ({
    'topic' : 'python'
})

print(result)