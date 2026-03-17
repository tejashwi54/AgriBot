from flask import Flask, render_template, request, jsonify
import random
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

app = Flask(__name__)

# --- 1. SETUP API KEY & MODELS ---
# Paste your Gemini API key below!
MY_API_KEY = ""

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=MY_API_KEY)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", api_key=MY_API_KEY)

# --- 2. LOAD DATA INTO VECTOR DB ---
def setup_database():
    loader = TextLoader("farming_tips.txt")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    return Chroma.from_documents(documents=splits, embedding=embeddings)

# Initialize the database when the server starts
db = setup_database()

# --- 3. WEB ROUTES ---
# This serves your HTML webpage
@app.route('/')
def home():
    return render_template('index.html')

# This is the API endpoint to generate a question
@app.route('/api/generate', methods=['GET'])
def generate_question():
    search_terms = ["crop rotation", "irrigation", "soil pH", "cover crops", "composting"]
    random_term = random.choice(search_terms)
    
    docs = db.similarity_search(random_term, k=1)
    context = docs[0].page_content
    
    prompt = f"Based on this text: '{context}', generate one single, clear quiz question for an agriculture student. Do NOT provide the answer."
    response = llm.invoke(prompt)
    
    # We send both the question and the context back to the frontend
    return jsonify({
        "question": response.content,
        "context": context
    })

# This is the API endpoint to evaluate the answer
@app.route('/api/evaluate', methods=['POST'])
def evaluate_answer():
    data = request.json
    user_answer = data.get('answer')
    context = data.get('context')
    question = data.get('question')
    
    prompt_template = PromptTemplate.from_template(
        "You are an expert Agriculture Tutor. \n"
        "Context Fact: {context} \n"
        "Question asked: {question} \n"
        "Student's Answer: {answer} \n"
        "Assess if the student is correct based ONLY on the context. "
        "If correct, praise them briefly. If incorrect, provide a deep, contextual explanation bridging their knowledge gap using the context."
    )
    prompt = prompt_template.format(context=context, question=question, answer=user_answer)
    response = llm.invoke(prompt)
    
    return jsonify({"feedback": response.content})

if __name__ == '__main__':
    # This runs your local web server
    app.run(debug=True, port=5000)