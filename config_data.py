# base url and models
base_url="https://ws-tyiismxfr22a50aw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
embedding_model= "text-embedding-v4"
rerank_model="qwen3-rerank"
chat_model = "qwen3.7-plus"

# saved file md5 path
md5_path = "./md5.txt"

# database name and path
collection_name = "rag"
persist_directory = "./chroma_db"

# chunk
chunk_size=1000
chunk_overlap=100
separators=["\n\n","\n",".","!","?","。 ","! ","? "," ",""]
max_split_num = 1000

# retriever and rerank
retriever_k = 20
rerank_top_n = 5
rerank_enabled=True

# session config
session_config = {
    "configurable": {
        "session_id": "user_001"
    }
}