import os
import re
from pathlib import Path

class DataProcessor:
    @staticmethod
    def clean_text(text):
        # Remove Headers (split at first double newline)
        parts = text.split('\n\n', 1)
        text = parts[1] if len(parts) > 1 else parts[0]
        
        # Remove Quotes and Signatures
        text = re.sub(r'^[>|].*$', '', text, flags=re.MULTILINE)
        text = text.split('\n-- \n')[0]
        
        # Remove URLs and Emails
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S*@\S*\s?', '', text, flags=re.MULTILINE)
        
        # Remove non-alphanumeric (keep basic punctuation for context)
        text = re.sub(r'[^a-zA-Z0-9\s.,!?\']', '', text)
        
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    @staticmethod
    def load_dataset(root_path):
        corpus = []
        base_dir = Path(root_path)
        if not base_dir.exists():
            raise FileNotFoundError(f"Path {root_path} not found.")

        for category_dir in base_dir.iterdir():
            if category_dir.is_dir():
                for file_path in category_dir.iterdir():
                    try:
                        with open(file_path, 'r', encoding='latin-1') as f:
                            content = DataProcessor.clean_text(f.read())
                            if len(content) > 50:
                                corpus.append(content)
                    except Exception:
                        continue
        return corpus