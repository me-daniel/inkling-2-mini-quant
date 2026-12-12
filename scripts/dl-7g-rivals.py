"""7.7 GB tier (12 Dec): fetch the two rival files at 7.76 GB (Ora 2.4bpw, Unsloth UD-IQ1_S). Run via disk-reserve."""
from huggingface_hub import hf_hub_download
for repo, f, d in (("oracomputing/Inkling-2-Mini-Ora-GGUF", "Inkling-2-Mini-Ora-2.4bpw.gguf", "models/ora"),
                   ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-IQ1_S.gguf", "models/unsloth")):
    print(hf_hub_download(repo, f, local_dir=d), flush=True)
