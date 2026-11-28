"""Copy finished results off the pod the moment they exist, so a stopped pod never takes them with it.
Uploads every /workspace/results-*.tar.gz not uploaded yet to a private Hugging Face dataset named
<your HF username>/quantprint-results, found from HF_TOKEN. HF_TOKEN must have WRITE access.
  python upload_results.py           upload new results
  python upload_results.py --check   prove uploads work before a run; exits 1 if they do not
"""
import glob, os, pathlib, sys, time

def api_and_repo():
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo = os.environ.get("RESULTS_REPO", f"{user}/quantprint-results")
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    return api, repo

def check():
    try:
        api, repo = api_and_repo()
        p = pathlib.Path("/tmp/upload-check.txt"); p.write_text(f"upload check {time.ctime()}\n")
        api.upload_file(path_or_fileobj=str(p), path_in_repo="upload-check.txt", repo_id=repo, repo_type="dataset",
                        commit_message="upload check")
        print(f"UPLOAD CHECK OK: results will go to https://huggingface.co/datasets/{repo}")
    except Exception as e:
        print(f"UPLOAD CHECK FAILED: {str(e).splitlines()[0][:200]}\nUse a Hugging Face token with WRITE access as HF_TOKEN.")
        sys.exit(1)

def main():
    files = sorted(glob.glob("/workspace/results-*.tar.gz")) + sorted(glob.glob("/workspace/logs*.tar.gz"))
    if not files:
        print("upload: no results files yet"); return 0
    try:
        api, repo = api_and_repo()
    except Exception as e:
        print(f"UPLOAD WARNING: {str(e).splitlines()[0][:200]}. Results stay only on this pod."); return 1
    marker = pathlib.Path("/workspace/.uploaded"); sent = set(marker.read_text().split()) if marker.exists() else set()
    bad = 0
    for f in files:
        name = pathlib.Path(f).name; stamp = f"{name}:{os.path.getsize(f)}"
        if stamp in sent:
            continue
        try:
            api.upload_file(path_or_fileobj=f, path_in_repo=name, repo_id=repo, repo_type="dataset", commit_message=f"add {name}")
            sent.add(stamp); marker.write_text("\n".join(sorted(sent)))
            print(f"uploaded {name} to huggingface.co/datasets/{repo}", flush=True)
        except Exception as e:
            bad += 1; print(f"UPLOAD WARNING: {name} failed ({str(e).splitlines()[0][:150]})", flush=True)
    return 1 if bad else 0

if __name__ == "__main__":
    check() if "--check" in sys.argv else sys.exit(main())
