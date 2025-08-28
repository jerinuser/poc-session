import os 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.9, api_key=api_key)


prompt = PromptTemplate(
    input_variables=["topic"],
    template="make a joke on {topic}",
)


chain = LLMChain(llm=llm, prompt=prompt)

result = chain.run("nature")

print(result)


