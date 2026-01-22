import boto3
import pandas as pd
import io
import json
import numpy as np
import os
from typing import List, Dict

# INITIALIZE AWS CLIENTS
region = os.environ.get('AWS_REGION', 'us-east-1')
s3 = boto3.client('s3', region_name=region)
bedrock_runtime = boto3.client('bedrock-runtime', region_name=region)

# Centralizing these keys here so if the bucket name changes, we only have to fix it in one spot.
BUCKET = "supplychainsw"
FILE_KEY = "supply_chain_data(2).csv"



def get_embedding(text: str) -> List[float]:
    """Generate embeddings using Amazon Titan Embeddings"""
    body = json.dumps({"inputText": text})
    response = bedrock_runtime.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=body
    )
    result = json.loads(response['body'].read())
    return result['embedding']

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Calculate cosine similarity between two vectors"""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr))

def query_rag(question: str) -> Dict:
    """Your original RAG Query Logic"""
    # Grab the latest supply chain data from our S3 'warehouse'
    obj = s3.get_object(Bucket=BUCKET, Key=FILE_KEY)
    df = pd.read_csv(io.BytesIO(obj['Body'].read()))
    #Cleanup column names (strip spaces, lowercase)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Prepare Knowledge Base
    documents = []
    embeddings_list = []
    for idx, row in df.iterrows():
        sku = str(row['sku'])
        stock = int(row['stock_levels'])
        content = f"""[SKU: {sku}] [STOCK: {stock}] [LOCATION: {row['location']}]
Product: {row['product_type']} (${row['price']})
Current Inventory: {stock} units.
Supplier: {row['supplier_name']} (Lead Time: {row['supplier_lead_time']} days).
Status: Defect rate at {row['defect_rates']:.1f}%."""
        
        documents.append({
            "content": content,
            "metadata": {"sku": sku, "stock": stock, "index": idx}
        })
        embeddings_list.append(get_embedding(content))

    # Retrieval logic
    question_embedding = get_embedding(question)
    similarities = []
    for i, doc_embedding in enumerate(embeddings_list):
        similarity = cosine_similarity(question_embedding, doc_embedding)
        similarities.append((i, similarity))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_indices = [idx for idx, _ in similarities[:100]]
    relevant_docs = [documents[i] for i in top_indices]
    context = "\n\n".join([doc["content"] for doc in relevant_docs])

    # Prompt
    prompt = f"""You are a strict Supply Chain Analyst. Use ONLY the provided context.
Return valid JSON only.

Required Format:
{{
  "answer_summary": "short summary",
  "detailed_list": [
    {{ "sku": "SKU_ID", "stock": 0, "risk_note": "note" }}
  ],
  "conclusion": "final thought"
}}

Context: {context}
Question: {question}
JSON Output:"""

    # Call Claude
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 2000,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}]
    })

    response = bedrock_runtime.invoke_model(
        modelId="eu.anthropic.claude-3-7-sonnet-20250219-v1:0",
        body=body
    )
    
    result = json.loads(response['body'].read())
    answer_text = result['content'][0]['text']
    
    try:
        return json.loads(answer_text)
    except:
        return {"raw_response": answer_text}

# LAMBDA HANDLER 

def lambda_handler(event, context):
    try:
        # Standardize input from Web or Test Console
        if isinstance(event.get('body'), str):
            body_data = json.loads(event['body'])
        else:
            body_data = event
            
        user_question = body_data.get("question", "What is the stock levels?")
        
        # Run logic
        response_data = query_rag(user_question)
        
        # CLEANUP: If Claude sent a string with ```json ... ```, strip it
        if isinstance(response_data, str):
            clean_str = response_data.replace("```json", "").replace("```", "").strip()
            response_data = json.loads(clean_str)
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json'
                
            },
            'body': json.dumps(response_data)
        }
    except Exception as e:
        return {
            'statusCode': 500,
            'body': json.dumps({"error": str(e)})
        }