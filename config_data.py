base_url="https://ws-tyiismxfr22a50aw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
embedding_model= "text-embedding-v4"
chat_model = "qwen3.7-plus"

md5_path = "./md5.txt"

collection_name = "rag"
persist_directory = "./chroma_db"

chunk_size=1000
chunk_overlap=100
separators=["\n\n","\n",".","!","?","。 ","! ","? "," ",""]
max_split_num = 1000

similarity_threshold = 10

session_config = {
    "configurable": {
        "session_id": "user_001"
    }
}