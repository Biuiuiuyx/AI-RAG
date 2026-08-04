model="text-embedding-v4"

md5_path = "./md5.txt"

collection_name = "rag"
persist_directory = "./chroma_db"

chunk_size=1000
chunk_overlap=100
separators=["\n\n","\n",".","!","?","。 ","! ","? "," ",""]
max_split_num = 1000

similarity_threshold = 1