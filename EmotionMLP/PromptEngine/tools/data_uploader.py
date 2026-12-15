import os
from huggingface_hub import HfApi

api = HfApi(token=os.getenv("HUGGING_FACE_EMOTION_MLP_CORPUS_BACKUP"))
api.create_repo(repo_id="superwarrior-2467/EmotionMLPCorpus", repo_type="dataset", exist_ok=True)
api.upload_file(
    path_or_fileobj="../output/output.jsonl",
    path_in_repo="data/prompt_raw.jsonl",
    repo_id="superwarrior-2467/EmotionMLPCorpus",
    repo_type="dataset",
)
