import os
import config_data as config
import hashlib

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
    with open(config.md5_path, 'w',encoding='utf-8') as f:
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
        self.chroma = None
        self.spliter = None

    def upload_by_str(self, data, filename):
        """Vectorize input string and save it to database"""
        pass

