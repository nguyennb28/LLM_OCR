from langchain_classic.document_loaders import PyPDFLoader

def load_pdf():
    loader = PyPDFLoader("./VAT-Sources/1_007_K26TAE_496_10057.pdf")
    pages = loader.load()