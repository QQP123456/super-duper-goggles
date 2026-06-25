# 测试 Qiskit 库的基础功能
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator 
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt

γ = [4.48, 4.03]
β = [1.34, 3.14]

qc = QuantumCircuit(4)

# 初始Hadamard层
for qubit in range(4):
    qc.h(qubit)

# 重复p层
# for p in range(2):
qc.rzz(γ[0], 3, 0)
qc.rzz(γ[0], 3, 1)
qc.rzz(γ[0], 3, 2)

for qubit in range(4):
    qc.rx(β[0], qubit)

qc.rzz(γ[1], 3, 0)
qc.rzz(γ[1], 3, 1)
qc.rzz(γ[1], 3, 2)

for qubit in range(4):
    qc.rx(β[1], qubit)

qc.measure_all()
print(qc.draw(output='text'))
# 运行模拟
simulator = AerSimulator()
compiled_circuit = transpile(qc, simulator)
job = simulator.run(compiled_circuit, shots=1024)
result = job.result()

# 获取测量结果
counts = result.get_counts()

# 按概率排序显示
total_shots = sum(counts.values())
# for state, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
#     probability = count / total_shots
#     print(f"|{state}⟩: {count:4d} 次 ({probability:.2%})")

# 可视化直方图
plot_histogram(counts, title=f'QAOA with p={2}')
plt.show()