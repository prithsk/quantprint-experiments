"""On your laptop: download every results file from <your HF username>/quantprint-results and unpack it here.
  $env:HF_TOKEN = "hf_..."; python download_results.py"""
import os, pathlib, tarfile
from huggingface_hub import HfApi, hf_hub_download
token = os.environ.get("HF_TOKEN"); api = HfApi(token=token)
repo = os.environ.get("RESULTS_REPO", f"{api.whoami()['name']}/quantprint-results")
for name in api.list_repo_files(repo, repo_type="dataset"):
    if name.endswith(".tar.gz"):
        with tarfile.open(hf_hub_download(repo, name, repo_type="dataset", token=token)) as t:
            t.extractall(pathlib.Path(__file__).parent)
        print(f"unpacked {name}")
