import os 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.9, api_key=api_key)

prompt_explain = PromptTemplate(
    input_variables=["topic"],
    template="explain the concept of {topic} in simple terms in 5 lines",
)

prompt_ad = PromptTemplate(
    input_variables=["explanation"],
    template="ask me a question on the concept of {explanation}, ask 5 questions in total",
)


example_chain = LLMChain(llm=model, prompt=prompt_explain)
ad_chain = LLMChain(llm=model, prompt=prompt_ad)

result1 = example_chain.run("blockchain")

result2 = ad_chain.run(result1)

print(result1)

print("=============================================================================")

print(result2)

