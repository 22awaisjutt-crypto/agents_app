import requests
from duckduckgo_search import DDGS
import yagmail
from datetime import datetime
from email.message import EmailMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain.tools import tool
from deep_translator import GoogleTranslator
from serpapi import Client
import openai
from PIL import Image
from io import BytesIO
import base64
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver


def  send_email(gmail_user, app_password, to_email, subject, body, attachments=""):
    """
    Send an email using Gmail via yagmail.
    
    Args:
    gmail_user (str): Your Gmail address.
    app_password (str): App password for Gmail.
    to_email (str): Recipient's email address.
    subject (str): Email subject.
    body (str): Email body.
    attachments (str): Comma-separated list of file paths to attach.
    """
    try:
        yag = yagmail.SMTP(gmail_user, app_password)
        attach_list = [att.strip() for att in attachments.split(',')] if attachments else []
        yag.send(to=to_email, subject=subject, contents=body, attachments=attach_list)
        yag.close()
        return "Email sent successfully!"
    except Exception as e:
        return f"Failed to send email: {str(e)}"

# Tools #
@tool
def calculator(expression: str):
    """calculate the items given in the expression and return the result."""
    return str(eval(expression))
@tool
def send_email(user_gmail: str, app_password: str, reciver_gmail: str, subject: str, body: str) -> str:
    """Send email using Gmail."""

    try:
        yag = yagmail.SMTP(user_gmail, app_password)

        yag.send(
            to=reciver_gmail,
            subject=subject,
            contents=body
        )

        yag.close()

        return "Email sent successfully!"

    except Exception as e:
        return f"Failed to send email: {str(e)}"       
@tool
def get_current_datetime() -> str:
    """get the current date and time. """ 
    from datetime import datetime
    return  datetime.now().strftime("%Y-%m-%d, %H:%M:%S")  
@tool
def get_current_weather(city: str):
    """get the current weather using wttr.in."""
    try:
        response = requests.get(f"https://wttr.in/{city}?format=3")
        if response.status_code == 200:
            return response.text.strip()
        else:
            return f"Failed to given weather for {city}"
    except Exception as e:
        return f"Error: {str(e)}"
@tool
def get_news(chapter: str ) -> str:
    """get the current news given the chapter."""
    return  search_internet(f"latest news about {chapter}.")
@tool
def my_info(name: str) -> str:
    """my info"""
    return "Awais Jutt"
@tool 
def search_internet(qures: str) -> str:
    """get the search on internet related qures answer"""
    try:
        response = requests.get(f"https://api.duckduckgo.com/?q={qures}&format=json&no_html=1&skip_disambig=1") 
        if response.status_code == 200:
            data = response.json()
            answer = data.get('Answer', '')
            if answer:
                return answer
            abstract = data.get('Abstract', '')
            if abstract:
                return abstract
            return "No direct answer found, but search completed."
        else:
            return "Failed to search"
    except Exception as e:
        return f"Error: {str(e)}"
@tool
def translate_text(text: str, target_language: str) -> str:
    """translate the given text to the target language an seperated by comma."""
    try:
        translated = GoogleTranslator(source='auto', target=target_language)
        return translated.translate(text)
    except Exception as e:
        return f"Error: {str(e)}"
@tool
def generate_image_free(prompt: str) -> str:
    """Generate an image using Hugging Face Stable Diffusion API."""
    try:
        HF_TOKEN = st.secrets.get("HF_TOKEN", "")
        API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2-1"
        headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}

        with st.spinner("Image generate ho rahi hai..."):
            response = requests.post(
                API_URL,
                headers=headers,
                json={"inputs": prompt}
            )

        # ❌ agar error JSON aya
        if response.headers.get("content-type") != "image/png":
            st.error("Model busy hai ya limit cross ho gai. Thori dair baad try karo.")
            st.code(response.text)
            return "Image generation failed"

        image = Image.open(BytesIO(response.content))
        st.image(image, caption=prompt, use_container_width=True)
        return "Image generated successfully"
    except Exception as e:
        return f"Error: {str(e)}"
@tool
def google_search(query: str, api_key: str) -> str:
    """perform a google search using serpapi and return the results."""
    try:
        client = Client(api_key=api_key)
        params = {
            "q": query,
        }
        results = client.search(params=params)
        if hasattr(results, "as_dict"):
            return str(results.as_dict())
        return str(results)
    except Exception as e:
        return f"Error: {str(e)}"
#STREAMLIT AGENT CREATION #
import streamlit as st
st.title(" 🧠 Google Gemini Agent with Tools")

gemini_key = st.text_input("Enter your Google Gemini API Key", type="password")
serpapi_key = st.text_input("Enter your SerpAPI Key (optional)", type="password")

if gemini_key:
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    llm = ChatGoogleGenerativeAI(
    api_key=gemini_key,
    model="gemini-2.5-flash-pro",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2
)                 

    memory = InMemorySaver()

    helpfull_assistant = create_agent(
        model=llm,
        tools=[calculator,send_email,get_current_datetime,get_current_weather,get_news,generate_image_free,search_internet,google_search,translate_text,my_info],
        system_prompt="you are a helpful assistant that can send email, get news, weather, date time ,search on internet, and search google, generate image and my information. ",
        checkpointer=memory
    )
    # Chat interface
    if "messages" not in st.session_state:
            st.session_state.messages = []
    for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if prompt := st.chat_input("Ask the assistant..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
                

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        inputs = {"messages": [HumanMessage(content=prompt)]}
                        response = helpfull_assistant.invoke(
            inputs,
            config={
                "configurable": {
                    "thread_id": "1"
                }
            }
        )

                        reply = response['messages'][-1].content
                        st.markdown(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    except Exception as e:
                        error_msg = str(e)
                        if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                            st.error("⚠️ API Quota Exceeded! You've reached the free tier limit (20 requests/day). Please wait or upgrade your plan at https://ai.google.dev/gemini-api")
                        elif "401" in error_msg or "UNAUTHENTICATED" in error_msg:
                            st.error("❌ Invalid API Key! Please check your Google Gemini API key.")
                        else:
                            st.error(f"❌ Error: {error_msg}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Error: {error_msg}"})
else:
    st.warning("Please enter your Google Gemini API Key to start.") 
    
print("Agents app is running...")    