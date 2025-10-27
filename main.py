from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vectors import retriever

model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about a pizza restaurant

Here are some relevant reviews {reviews}

Given the review above, answer the question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    question = input("Ask a question (q to exit): ")

    if question == "q":
        break

    reviews = retriever.invoke(question)

    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)