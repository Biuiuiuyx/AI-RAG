import os
import config_data as config
import hashlib
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime

def check_md5(md5_str: str) -> bool:
    """Checks if the md5sum of the input file is correct."""
    if not os.path.exists(config.md5_path):
        open(config.md5_path, 'w',encoding='utf-8').close()
        return False
    else:
        for line in open(config.md5_path, 'r', encoding='utf-8').readlines():
            line = line.strip()
            if md5_str == line:
                return True
    return False


def save_md5(md5_str: str) -> None:
    """Saves the md5sum of the input file to disk."""
    with open(config.md5_path, 'a',encoding='utf-8') as f:
        f.write(md5_str + "\n")
        f.close()


def get_string_md5(input_str: str, encoding = "utf-8") -> str:
    """Checks if the md5sum of the input file is correct."""
    str_bytes = input_str.encode(encoding=encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    md5_val = md5_obj.hexdigest()
    return md5_val


class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config.persist_directory, exist_ok=True)
        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(model=config.embedding_model),
            persist_directory=config.persist_directory,
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def upload_by_str(self, data: str, filename):
        """Vectorize input string and save it to database"""
        md5_value = get_string_md5(data)
        if check_md5(md5_value):
            print("ALREADY IN DATABASE!")
            return False

        if len(data) > config.max_split_num:
            knowledge_chunks = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator":"lastXuan",
        }
        self.chroma.add_texts(
            texts=knowledge_chunks,
            metadatas=[metadata]*len(knowledge_chunks),
        )

        save_md5(md5_value)
        return True

if __name__ == "__main__":
    service = KnowledgeBaseService()
    print(service.upload_by_str("jaychou","testfile"))