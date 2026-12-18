cd D:/Downloads/tp-nn
until [ $(grep -c DEV nn/queue1.out) -ge 4 ]; do sleep 20; done
P=nn/.venv/Scripts/python.exe
$P nn/train.py --name big90 --minutes 90 --R 4 --C 4 --PR 4 --PC 4 --hidden 384,384,384 --K 6 --batch 98304
$P nn/export.py nn/runs/big90/model.pt D:/Downloads/truepix-bench/offnet/big90
