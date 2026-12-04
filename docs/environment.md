# Environnement matériel et logiciel vérifié (Phase 3 — 2026-12-04)

| Composant | Version / Modèle réel mesuré | Source |
|---|---|---|
| **OS** | Windows 11 (amd64) | `mvn -v` |
| **GPU physique** | **NVIDIA GeForce RTX 3060 Laptop GPU** (`6144 MiB VRAM`) + Intel UHD Graphics | `results/tests/gpu_check.log` |
| **Driver NVIDIA / CUDA max** | Driver `617.48` (WDDM), CUDA UMD `13.4` | `nvidia-smi` (`gpu_check.log`) |
| **Python** | Python `3.11` | session |
| **PyTorch installé** | `2.15.0+cpu` (`cuda_build: None`, `cuda_avail: False`) — *téléchargement du wheel `torch+cu126` (2.60 Go) bloqué par `ReadTimeoutError` sur la connexion actuelle (~100–200 Ko/s)* | `results/tests/gpu_check.log` |
| **Java / Maven** | Oracle JDK `25 LTS`, Apache Maven `3.9.14` | `mvn -v` |
| **Docker / Compose** | Docker Desktop `4.100.1`, Engine `29.9.3`, Docker Compose `v5.7.1` | `docker version` |
| **LaTeX** | MiKTeX `pdflatex` | `results/tests/pdflatex_article.log` |

## Commande pour activer CUDA sur une connexion plus rapide
```powershell
# Téléchargement résumable du wheel CUDA 12.6 (2.60 Go), puis installation :
curl.exe -C - -L -o torch_cu126.whl https://download-r2.pytorch.org/whl/cu126/torch-2.14.1%2Bcu126-cp311-cp311-win_amd64.whl
python -m pip install --force-reinstall --no-deps torch_cu126.whl
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Puis lancer le pipeline GPU complet déjà prêt :
python ml/gpu_full_pipeline.py
python ml/latency_cpu_gpu.py
```
