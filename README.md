python3 -m venv .venv
source .venv/bin/actívate
pip install -r requirements.txt

python3 server.py --workers 2 --epochs 200 --port 65432
python3 worker.py --host 192.168.1.9 --port 65432
