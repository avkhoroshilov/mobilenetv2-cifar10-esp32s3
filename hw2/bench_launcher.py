"""Маленький stdlib-процесс перед worker для корректного peak RSS после fork.

Linux ru_maxrss может учитывать RSS родителя до exec. Прямой запуск из процесса
PyTorch тогда завышает память ORT. Этот промежуточный процесс не импортирует
Torch/NumPy/ORT: worker наследует его небольшой текущий RSS, а не большой RSS
обучающего процесса. Таймер включается уже внутри конечного worker.
"""
import subprocess
import sys


if __name__ == '__main__':
    subprocess.run([sys.executable,'-m','hw2.bench_worker',*sys.argv[1:]],check=True)
