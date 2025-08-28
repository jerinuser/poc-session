import os 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.9, api_key=api_key)


prompt = PromptTemplate(
    input_variables=["name","skill","goal"],
    template="write a linkedin bio for a person named {name} who is skilled in {skill} and wants to achieve {goal} give me only one result",
)

chain = LLMChain(llm=llm, prompt=prompt)

result = chain.run(
    {
        "name":"Jerin",
        "skill":"Python programming",
        "goal":"to become a data scientist"
        }
    )

print(result)

