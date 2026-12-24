cd D:/Downloads/tp-nn
P=nn/.venv/Scripts/python.exe
$P nn/train.py --name base30 --minutes 30
$P nn/train.py --name win4 --minutes 30 --R 4 --C 4 --PR 3 --PC 3
$P nn/train.py --name fixed30 --minutes 30 --norm fixed
$P nn/train.py --name wide384 --minutes 30 --R 4 --C 4 --PR 3 --PC 3 --hidden 384,384
