import asyncio
import streamlit as st
from dotenv import load_dotenv
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig
import os

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())




# Load environment variables
load_dotenv()

google_api_key = os.getenv("GEMINI_API_KEY")

# Setup Gemini client and model
client = AsyncOpenAI(
    api_key=google_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

config = RunConfig(
    model=model,
    model_provider=client,
    tracing_disabled=True
)

agent = Agent(
    name="Smart Product Agent",
    model=model,
    instructions=(
        "You are a helpful assistant that suggests medicine based on user needs. "
        "If the user describes a problem (e.g., 'I have a headache'), suggest a suitable product "
        "or medicine and explain why it is appropriate."
    )
)

# Streamlit UI
st.set_page_config(page_title="Smart Product Agent", layout="centered")
st.title("💊 Smart Product Recommender")

user_input = st.text_input("🤖 Ask your question:", placeholder="e.g., I have a sore throat")

if st.button("Get Suggestion") and user_input.strip() != "":
    with st.spinner("Thinking..."):
        result = Runner.run_sync(agent, user_input, run_config=config)
        st.success("Recommendation:")
        st.markdown(result.final_output)
