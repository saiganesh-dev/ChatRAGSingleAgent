import os 
import certifi 
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from langchain_classic import hub
from langchain.tools import tool
import requests
from langsmith import Client
from langchain_classic.agents import AgentExecutor, create_react_agent

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

# ==========================================
# STREAMLIT PAGE CONFIG
# ==========================================


st.set_page_config(
    page_title="Agentic AI Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Agentic AI Assistant")
st.markdown("Search + Weather AI Agent using LangChain")

#==========================================
#SEARCH TOOL
#=========================================

search_tool = TavilySearch(
    tavily_api_key=TAVILY_API_KEY,
    max_results=3
)
result=search_tool.invoke("What is the weather in New York City today?")

@tool
def chat_tool(query: str) -> str:
    """Chat with the AI model."""
    llm = ChatOpenAI(model="gpt-4o", api_key=OPENAI_API_KEY)
    response = llm.invoke(query)
    return response

llm=ChatOpenAI(model_name="gpt-4o",openai_api_key=OPENAI_API_KEY)
result=llm.invoke("What is the weather in New York City today?")


@tool   
def weather_tool(location: str) -> str:
    """Get the current weather for a city or location."""
    response = requests.get(
        "https://api.apilayer.net/weatherstack/current",
        params={"access_key": WEATHERSTACK_API_KEY, "query": location},
        timeout=10,
    )
    response.raise_for_status()
    return str(response.json())

tools=[search_tool,weather_tool]


client = Client()
prompt = client.pull_prompt("hwchase17/react",dangerously_pull_public_prompt=True)

agent=create_react_agent(llm=llm,tools=tools,prompt=prompt)

agent_executor=AgentExecutor(agent=agent,tools=tools,verbose=True,handle_parsing_errors=True)





# ==========================================
# UI INPUT
# ==========================================

user_query = st.text_input(
    "Enter your query:",
    placeholder="Example: Find the capital of India and current weather"
)

# ==========================================
# RUN AGENT
# ==========================================

if st.button("Run Agent"):

    if user_query:

        with st.spinner("Agent is thinking..."):

            try:
                response = agent_executor.invoke({
                    "input": user_query
                })

                st.success("Response Generated")

                st.markdown("## Final Response")
                st.write(response["output"])

            except Exception as e:
                st.error(f"Error: {str(e)}")

    else:
        st.warning("Please enter a query")
