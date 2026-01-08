from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

from typing import List

model = OllamaLLM(model="deepseek-ocr")

class Document(BaseModel):
    title: str = Field(description="Post title")
    author: str = Field(description="Post author")
    summary: str = Field(description="Post summary")
    keywords: List[str] = Field(description="Keywords used")
    

parser = JsonOutputParser(pydantic_object=Document)

def load_pdf():
    loader = PyPDFLoader("./VAT-Sources/1_007_K26TAE_496_10057.pdf")
    pages = loader.load()

    return pages

prompt = PromptTemplate(
    template="Extract the information as specified.\n{format_instructions}\n{content}",
    input_variables=["context"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

pages = load_pdf()

chain = prompt | model | parser

response = chain.invoke({
    "context": pages
})

print(response)
